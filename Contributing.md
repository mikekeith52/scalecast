# Contributing

## 1. Quickstart & Environment Setup

1. **Clone the repository:** create local working copy of the environment.
2. **Create a branch:** Use a descriptive name or a branch linked to an open issue.
3. **Make your changes:** Create/edit all necessary python files.
4. **Test Changes:** Follow procedures found in the [`test`](https://github.com/mikekeith52/scalecast/tree/main/test) directory.
5. **(Optional) Update docs:** If anything major changed in the documentation layout expected in read the docs, make the requisite updates in [`docs`](https://github.com/mikekeith52/scalecast/tree/main/docs).
6. **Commit and Push:** Use a descriptive commit message and push changes to your development branch.
7. **Open a Pull Request:** Use the release.md template for new releases: `gh pr create --template "release.md"`. Assign a repo maintainer to review the changes.

---

## 2. Reporting Issues & Feature Proposals

Search existing open and closed issues first to avoid duplicates.

---

### 1. Bug Reports
Use this when existing code exhibits unexpected behavior, crashes, or violates expected contracts.

- **Checklist before submitting:**
  - Verify against the latest version on `main`.
  - Ensure sensitive data (PHI/PII/tokens/passwords) is stripped from logs and traces.
- **What to include:**
  - **Environment details:** Python version and package version (`pip show <package-name>`).
  - **Minimal Reproducible Example (MRE):** A self-contained code snippet demonstrating the bug.
  - **Traceback:** The full stack trace wrapped in triple backticks.
  - **Expected vs. Actual Behavior:** What you anticipated versus what actually happened.

---

### 2. Feature Requests (Existing Packages)
Use this to propose improvements, new utilities, or extensions to an existing library.

- **What to include:**
  - **Problem Statement:** What workflow or technical constraint is currently blocked or suboptimal?
  - **Proposed Solution:** Describe the desired API surface (function signatures, classes, configuration parameters).
  - **Breaking Change Assessment:** Will this change alter existing method signatures or defaults?

---