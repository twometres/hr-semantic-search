using System.ComponentModel.DataAnnotations.Schema;
using Microsoft.EntityFrameworkCore;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen();
builder.Services.AddHttpClient();

var connString = builder.Configuration.GetConnectionString("DefaultConnection")
    ?? "Host=postgres;Port=5432;Database=hr_search;Username=postgres;Password=postgres";

builder.Services.AddDbContext<SearchDbContext>(opt => opt.UseNpgsql(connString));

var app = builder.Build();

// Автоматическое создание таблицы в PostgreSQL при старте
using (var scope = app.Services.CreateScope())
{
    var db = scope.ServiceProvider.GetRequiredService<SearchDbContext>();
    db.Database.EnsureCreated();
}

app.UseSwagger();
app.UseSwaggerUI();

var searchServiceUrl = Environment.GetEnvironmentVariable("SEARCH_SERVICE_URL") ?? "http://search-service:8000";

// 1. Получить все резюме из PostgreSQL
app.MapGet("/api/resumes", async (SearchDbContext db) =>
    await db.Resumes.OrderBy(r => r.Id).ToListAsync());

// 2. Добавить резюме в PostgreSQL + проиндексировать чанки в Qdrant
app.MapPost("/api/resumes", async (CreateResumeDto dto, SearchDbContext db, IHttpClientFactory httpFactory) =>
{
    var resume = new Resume
    {
        CandidateName = dto.CandidateName,
        ContactEmail = dto.ContactEmail,
        Department = dto.Department,
        Status = "ACTIVE",
        ResumeText = dto.ResumeText
    };

    db.Resumes.Add(resume);
    await db.SaveChangesAsync();

    var client = httpFactory.CreateClient();
    var indexResponse = await client.PostAsJsonAsync($"{searchServiceUrl}/index", new
    {
        resume_id = resume.Id,
        candidate_name = resume.CandidateName,
        department = resume.Department,
        text = resume.ResumeText
    });

    var indexInfo = await indexResponse.Content.ReadFromJsonAsync<object>();
    return Results.Created($"/api/resumes/{resume.Id}", new { resume, vectorIndexing = indexInfo });
});

// 3. Традиционный полнотекстовый поиск в PostgreSQL (точное вхождение подстроки)
app.MapGet("/api/resumes/search/fulltext", async (string q, SearchDbContext db) =>
{
    var results = await db.Resumes
        .Where(r => EF.Functions.ILike(r.ResumeText, $"%{q}%"))
        .Select(r => new
        {
            r.Id,
            r.CandidateName,
            r.Department,
            r.Status,
            r.ResumeText
        })
        .ToListAsync();

    return Results.Ok(new
    {
        searchType = "Full-Text (PostgreSQL ILIKE)",
        query = q,
        totalFound = results.Count,
        results
    });
});

// 4. Семантический поиск (Qdrant HNSW + обогащение данными из PostgreSQL)
app.MapGet("/api/resumes/search/semantic", async (string q, string? department, int? topK, SearchDbContext db, IHttpClientFactory httpFactory) =>
{
    var client = httpFactory.CreateClient();
    var response = await client.PostAsJsonAsync($"{searchServiceUrl}/search", new
    {
        query = q,
        top_k = topK ?? 5,
        department
    });

    var hits = await response.Content.ReadFromJsonAsync<List<SemanticHitDto>>() ?? new();
    var resumeIds = hits.Select(h => h.resume_id).Distinct().ToList();

    // Подтягиваем актуальные метаданные из реляционной БД PostgreSQL
    var dbResumes = await db.Resumes
        .Where(r => resumeIds.Contains(r.Id))
        .ToDictionaryAsync(r => r.Id);

    var enrichedResults = hits.Select(h =>
    {
        dbResumes.TryGetValue(h.resume_id, out var dbRec);
        return new
        {
            resumeId = h.resume_id,
            candidateName = h.candidate_name,
            contactEmail = dbRec?.ContactEmail,
            status = dbRec?.Status,
            department = h.department,
            chunkIndex = h.chunk_index,
            matchedFragment = h.matched_fragment,
            similarityScore = h.similarity_score
        };
    });

    return Results.Ok(new
    {
        searchType = "Semantic Vector Search (Qdrant Cosine + PostgreSQL)",
        query = q,
        departmentFilter = department,
        totalFound = hits.Count,
        results = enrichedResults
    });
});

app.Run();

public record CreateResumeDto(string CandidateName, string ContactEmail, string Department, string ResumeText);
public record SemanticHitDto(int resume_id, string candidate_name, string department, int chunk_index, string matched_fragment, double similarity_score);

[Table("resumes")]
public class Resume
{
    [Column("id")] public int Id { get; set; }
    [Column("candidate_name")] public string CandidateName { get; set; } = string.Empty;
    [Column("contact_email")] public string ContactEmail { get; set; } = string.Empty;
    [Column("department")] public string Department { get; set; } = string.Empty;
    [Column("status")] public string Status { get; set; } = "ACTIVE";
    [Column("resume_text")] public string ResumeText { get; set; } = string.Empty;
    [Column("created_at")] public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}

public class SearchDbContext : DbContext
{
    public SearchDbContext(DbContextOptions<SearchDbContext> options) : base(options) { }
    public DbSet<Resume> Resumes => Set<Resume>();
}