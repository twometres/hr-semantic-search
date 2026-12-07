CREATE TABLE resumes (
    id SERIAL PRIMARY KEY,
    candidate_name VARCHAR(150) NOT NULL,
    contact_email VARCHAR(150) NOT NULL,
    resume_text TEXT NOT NULL,
    status VARCHAR(50) NOT NULL DEFAULT 'NEW',          -- NEW, SCREENING, INTERVIEW, OFFER, REJECTED
    assigned_recruiter VARCHAR(100),
    department VARCHAR(100),                           -- ML: Backend, Frontend, Data Science, DevOps, QA
    grade VARCHAR(50),                                 -- ML: Junior, Middle, Senior
    employment_type VARCHAR(100),                      -- ML: Full-time, Project, Internship
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);