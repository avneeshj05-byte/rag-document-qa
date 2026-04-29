# Git Commands — Push DocMind to GitHub

Run these commands **from inside the `docmind/` root folder**.

---

## Step-by-step

```bash
# 1. Move into the project root (adjust path to wherever you saved the folder)
cd docmind

# 2. Initialise a new Git repository
git init

# 3. Stage all files
git add .

# 4. Create the first commit
git commit -m "Initial integration of frontend and backend"

# 5. Rename the default branch to main (Git ≥ 2.28 may already use main)
git branch -M main

# 6. Add the remote origin (your GitHub repo)
git remote add origin https://github.com/avneeshj05-byte/repo-name.git

# 7. Push to GitHub
git push -u origin main
```

---

## If the remote repo already has commits (e.g. a README added on GitHub)

```bash
git pull origin main --allow-unrelated-histories
git push -u origin main
```

---

## Verify

```bash
git remote -v          # should show origin → your repo URL
git log --oneline      # should show your commit
git status             # should show "nothing to commit"
```
