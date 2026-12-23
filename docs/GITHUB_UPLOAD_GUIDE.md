# How to Upload This Project to GitHub

1. Sign in to GitHub and create a new public repository named **`titanic-passenger-survival-study`**.
2. Upload all files and folders (`data`, `notebooks`, `src`, `models`, `dashboard`, `charts`, `screenshots`, `docs`, `README.md`, `requirements.txt`, `LICENSE`, `.gitignore`).
3. Or use Git CLI:
   ```powershell
   cd C:\Users\sibiy\.gemini\antigravity\scratch\titanic-passenger-survival-study
   git init
   git branch -M main
   git add .
   git commit -m "Initial commit: Titanic passenger survival study"
   git remote add origin https://github.com/<YOUR-USERNAME>/titanic-passenger-survival-study.git
   git push -u origin main
   ```
4. To host the interactive dashboard live on **GitHub Pages**, open **Settings → Pages**, choose **`main` / `/ (root)`**, and visit:
   `https://<YOUR-USERNAME>.github.io/titanic-passenger-survival-study/dashboard/titanic_dashboard.html`
