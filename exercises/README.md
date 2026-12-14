# Exercises

One folder per lesson. Write your code here: Claude can read and run these files
directly, so just say **"check lesson N"** instead of copy-pasting.

| Lesson | When | Folder | Needs |
|--------|------|--------|-------|
| 1 | Mon 14 Dec, morning | `lesson01/` | plain Python 3 |
| 2 | Mon 14 Dec, night | `lesson02/` | NumPy (run `source .venv/bin/activate` first) |
| 6 | Wed 16 Dec, night | `lesson06/` | plain Python 3 |

- Week 1 runs on your Mac's CPU. From Lesson 2 we use NumPy (about 40 MB, installed into a small project-only environment).
- Later GPU weeks: Google Colab or Modal. Results and code still come back into this folder.

## Reading them on the website

Every exercise also has a read-only page on the site: `exercises.html` lists them all.
Rebuild those pages with `python3 tools/build_exercises.py`. It reads the code from git's
index (the committed or staged version), never from your working file, so your own
solutions are not published. Only commit the blank template of each exercise.
