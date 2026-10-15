# Git Cliff Notes for the AME70732 Final Project

Enough Git to run your team repository. If you get stuck, paste the relevant
section of this file plus the error message into an AI assistant and ask it to
walk you through the fix. Commands are for a terminal (macOS/Linux shell, or
Git Bash / PowerShell on Windows).

## Git primer: the mental model

Git is a version-control system: it records snapshots of your project so you
can see who changed what and when, go back to any earlier state, and merge
work done by several people on the same files.

- A **repository** (repo) is a folder whose complete history Git tracks. Each
  member has a full copy on their own machine (the *local* repo); the shared
  copy on GitHub/Bitbucket is called the *remote*, nicknamed `origin`.
- A **commit** is one snapshot of the whole project plus a message, your name,
  and a timestamp. The history is a chain of commits. Commits are what the
  instructor reads to see who did what.
- Changing a file does not change the repo. You first **stage** the files you
  want included (`git add`), then **commit** them. Staging lets you commit a
  coherent subset of your edits.
- Commits live only on your machine until you **push** them to the remote.
  **Pull** fetches your teammates' commits from the remote and merges them into
  your copy.
- A **branch** is a named line of development. `main` is the default. A
  feature branch lets you work on something risky without disturbing `main`,
  then **merge** it back when it works.
- A **merge conflict** happens when two people edited the same lines; Git
  stops and asks a human to choose. It is routine, not a disaster.
- A **tag** is a permanent, human-readable name for one commit (you will tag
  the graded commit `final`).

Everything below is just these ideas typed out.

## 0. Course requirements (from Section 1.2 of the handout)

- One **private** repository per team on GitHub or Bitbucket.
- Invite `mzahr@nd.edu` as a collaborator (read access is enough).
- **Every member commits under their own account.** The commit history is used
  to assess individual contributions, so do not share one account or let one
  person commit everyone's work.
- Commit regularly over the semester, not once at the deadline.
- Before the deadline, tag the commit to be graded: `final` (Section 6 below).

## 1. One-time setup (each member, each computer)

*What this does:* tells Git who you are (stamped on every commit), and sets up
credentials so you can push to the remote without typing a password.

```bash
git config --global user.name  "Your Name"
git config --global user.email "netid@nd.edu"   # the email on your GitHub/Bitbucket account
git config --global init.defaultBranch main
git config --global pull.rebase false
```

Use the same email here as on your GitHub/Bitbucket account, or your commits
will not be linked to you.

**Authentication.** Set up SSH keys once (recommended):
[GitHub guide](https://docs.github.com/en/authentication/connecting-to-github-with-ssh),
[Bitbucket guide](https://support.atlassian.com/bitbucket-cloud/docs/set-up-an-ssh-key/).
Alternatively install the GitHub CLI and run `gh auth login`.

## 2. Create the team repository (one person) and clone it (everyone)

*What this does:* makes the shared remote repo and gives every member a local
copy linked to it.

1. On GitHub/Bitbucket: *New repository*, **Private**, add a README and a
   `.gitignore` for your language (Python, MATLAB, or Julia).
2. *Settings → Collaborators*: add your teammates and `mzahr@nd.edu`.
3. Everyone clones it:

```bash
git clone git@github.com:TEAM/REPO.git     # SSH form; or the https URL
cd REPO
```

## 3. The daily loop: pull, edit, commit, push

*What this does:* syncs your copy with the team's, records your work as a
commit under your name, and shares it. This is 90% of Git use.

```bash
git pull                      # get teammates' work first
# ... edit files ...
git status                    # what changed?
git diff                      # line-by-line changes (q to quit)
git add path/to/file.py       # stage specific files (or `git add -A` for everything)
git commit -m "Add Rusanov flux for 1D advection"
git push                      # upload to the shared repo
```

Rules of thumb:

- Commit small, logical units with a message that says *what* and *why*
  ("Fix sign error in ghost-cell BC", not "updates").
- Pull before you start and before you push.
- Do **not** commit large generated files (figures that regenerate, `.mat`
  dumps, `__pycache__/`, `.ipynb_checkpoints/`, LaTeX `.aux/.log`). Add
  patterns to `.gitignore`.
- A commit is local until you `git push`. If your teammates can't see your
  work, you haven't pushed.

## 4. Branches

*What this does:* isolates a piece of work from `main` so you can commit
freely without breaking the shared code, then folds it back in once it works.

Working directly on `main` is fine for a three-person team if you pull often.
Use a branch when a change will take more than a sitting or might break
`main` for others (e.g., a new equation class, the Part 6 extension).

```bash
git switch -c feature/weno       # create and switch to a new branch
# ... commit as usual ...
git push -u origin feature/weno  # first push of a new branch
```

Bring it back into `main` when it works and the tests pass:

```bash
git switch main
git pull
git merge feature/weno
git push
git branch -d feature/weno       # delete the merged branch (optional)
```

Or open a *pull request* on GitHub/Bitbucket instead of merging locally; this
gives teammates a chance to look at the diff first.

Useful: `git branch` (list), `git switch NAME` (change branch),
`git log --oneline --graph --all` (picture of the history).

## 5. When things go wrong

*What this does:* the handful of recoveries you will actually need. Almost
nothing committed is ever lost; the fixes below are about getting unstuck.

**`git push` is rejected ("fetch first" / "non-fast-forward").**
Someone pushed before you. Run `git pull`, resolve any conflicts (below), then
`git push` again.

**Merge conflict.** Git marks the file with `<<<<<<<`, `=======`, `>>>>>>>`.
Open it, keep the correct version (often both halves), delete the markers, then

```bash
git add the/conflicted/file
git commit                       # finishes the merge
```

Conflicts in binary files (`.mat`, `.png`, `.pdf`) cannot be merged: pick one
side with `git checkout --ours FILE` or `--theirs FILE`, then `git add` it.

**Undo uncommitted edits to a file.** `git restore FILE` (irreversible).

**Unstage a file you added by mistake.** `git restore --staged FILE`.

**Fix the last commit message or add a forgotten file (not yet pushed).**
`git add FILE; git commit --amend`. Never amend or rebase commits that are
already pushed; make a new commit instead.

**Accidentally committed a huge or secret file.** Stop and ask (an AI
assistant or the instructor) before pushing; once pushed, it is in the shared
history.

**See who changed what.** `git log -p FILE`, `git blame FILE`,
`git log --author="Name" --oneline`.

## 6. Before the deadline: tag the graded commit

*What this does:* puts a permanent label `final` on the exact commit the
instructor should grade and uploads that label to the remote.

```bash
git pull                          # make sure main is complete and pushed
git tag -a final -m "Final project submission"
git push origin final             # tags are not pushed by `git push` alone
```

Check on the GitHub/Bitbucket web page that the tag `final` appears. If you
need to move it (before the deadline only):

```bash
git tag -d final
git push origin :refs/tags/final
git tag -a final -m "Final project submission"
git push origin final
```

## 7. Cheat sheet

*What this is:* the commands above in one table.

| Task | Command |
|---|---|
| Copy the repo | `git clone URL` |
| What changed? | `git status`, `git diff` |
| Stage + commit | `git add FILE`, `git commit -m "msg"` |
| Share / get work | `git push`, `git pull` |
| New branch | `git switch -c NAME` |
| Change branch | `git switch NAME` |
| Merge branch into current | `git merge NAME` |
| History | `git log --oneline --graph --all` |
| Discard local edits | `git restore FILE` |
| Tag for grading | `git tag -a final -m "..."`, `git push origin final` |
