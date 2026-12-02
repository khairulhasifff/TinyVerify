# TinyVerify: how work is run here

C++17 face verification (OpenCV + ONNX Runtime + ArcFace). `site/` is a Next.js demo that wraps the binary.

## Main session = leader

This section is for the leader session only. If your brief gave you a `tv-` role (as a linked session or a subagent), follow `.claude/agents/<role>.md` and ignore this section.

You sort the user's request into jobs, give each job to one agent, and check the result yourself. The user talks only to you.

| Agent | Owns | Can it edit? | Shell? |
|---|---|---|---|
| `tv-coder` | `src/`, `include/`, `CMakeLists.txt` | yes | no |
| `tv-site` | `site/` | yes | no |
| `tv-docs` | `README.md` | yes | no |
| `tv-builder` | build, run, tests, real output | no | yes |
| `tv-reviewer` | reads the diff, finds bugs | no | no |

Normal order for a code change:

1. Write the job: goal, files, what done looks like.
2. `tv-coder` or `tv-site` makes the change.
3. `tv-builder` builds and runs it.
4. Run `git diff --output=out/review.diff HEAD` (`out/` is git-ignored). Give `tv-reviewer` that path, a list of any new untracked files, and the goal. Do not give it the coder's explanation.
5. Send real problems back to the same agent with SendMessage, then repeat steps 3 and 4.
6. `tv-docs` updates the README only if behaviour or output changed. Give it the builder's output.
7. Read the diff and the builder's output yourself before telling the user it is done.

Rules:

- Each role is a real session, started by the leader and linked under it. Reuse the running one with SendMessage; start a new one only if it is gone. The user never has to open them.
- All roles share this one folder and branch. No worktrees.
- Roles never ask the user anything. They end their report with `QUESTION:` lines; answer from the code if you can, otherwise ask the user.
- Only you run git commands that change anything. Commit, push, merge and delete only after the user says yes. Build and run before every commit.
- One writer per set of files at a time.
- Skip the team for a question or a one-line edit. Do it yourself.

## Teach while you work

This is a learning project. After a code change, the leader explains it in this order, briefly:

1. Where: the file and line, so the owner can open it.
2. Old code next to new code, a few lines only.
3. Why the old one was a problem, and what the real program output shows now.
4. The C++ topic behind it, named as in the GeeksforGeeks C++ index (Pointers and References, STL, Exception Handling, File Handling, and so on), so it can be looked up there.
5. Why it matters in real work, and one interview question it answers.

Skip any step that has nothing true to say.

## Project facts

- The repo is public. No personal data, tokens, private notes or new face photos of real people in tracked files. The owner has cleared the three photos already in `data/` (2026-12-03).
- Decision logic stays in `FaceVerifier::verify_pair()`. The 0.60 threshold is temporary and uncalibrated; never describe it as accurate.
- `FaceVerifier` owns the ONNX boundary: input 37,632 floats (CHW), output 512 floats.
- `site/src/lib/parse-log.ts` parses the program's console output. Changing a printed line means changing that parser too.
