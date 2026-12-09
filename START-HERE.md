# LsPrefs — complete project

Public website: https://lsprefs.himsibaba745270.chatgpt.site/

## Open on Windows

1. Extract this ZIP to a folder.
2. Install Python 3 if it is not already installed.
3. Double-click Start-LsPrefs.bat.

The browser opens at http://127.0.0.1:8765/. Keep the command window open while using the site. No Python packages, Node, or build step are required to view it. The interactive site needs a local server; do not open dist/index.html directly.

On macOS or Linux, run `python3 start.py` in the extracted folder.

## Push to your private GitHub repository

Install Git and GitHub CLI, then open a terminal in this folder:

```sh
gh auth login
git init -b main
git add .
git commit -m "Add LsPrefs atlas, data and modeling work"
gh repo create khperera/LsPrefs --private --source . --remote origin --push
```

Sign in as khperera. The create command expects that khperera/LsPrefs does not already exist. If it does exist, connect the appropriate remote and review its history before pushing.

## Contents

- dist/: complete static website, bundled D3, data, and cropped source images.
- analysis/: modeling scripts, saved vectors, validation results, and island-name search evidence.
- research/: book summaries and research data.
- README.md: technical background and reconstruction instructions.
- SOURCE-COMMIT.txt: source revision of this export.

The public website works independently of GitHub. This ZIP has all 138 tracked source files from the current release, plus these launch instructions. Git metadata and credentials are excluded.
