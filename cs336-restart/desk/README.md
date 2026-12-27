# CS336 Desk

[Open the running editor](http://127.0.0.1:6336/) · [Unicode](../homework/01.md) · [BPE](../homework/02.md) · [Course notes](../lessons/01-basics.md#01-text-bytes-and-tokens)

On macOS, double-click **Open Desk.command** in Finder to start or reopen the editor. If you start the server this way, keep its Terminal window open. For a side-by-side layout, open the local address in the chat browser pane.

On another machine use Node.js 20 or later. From this directory run `npm ci` once, then `npm start`. The server listens on 127.0.0.1, port 6336 by default. Stop it with Ctrl+C. Run `npm test` to check workspace and HTTP behavior in temporary directories.

## First session

1. Use **Run** to try the warm-up in `unicode.py`. Use the **>>>** line to evaluate a Python expression and see what the interpreter shows. The console retains variables from the latest script run. Use ↑ and ↓ for history. End an indented console block with a blank line.
2. Read the active question above the editor. The page link opens Stanford's handout. **¶** toggles visible marks for whitespace and control characters in captured output. Make your observations with it turned off first.
3. Choose **Answer** to jump to the current part in `01.md`. Type over the selected placeholder. **Code** switches back to Python. Use the arrows beside the question to move between parts.
4. Use the explorer to create files or select a prompt. In a narrow pane, open it with the top-left button. Drag the separator to resize the console.
5. Choose **02 · BPE → First merge** or advance past Unicode 2(c). **Answer** opens the corresponding spot in `02.md`. **Code** returns to `pairs.py` for small experiments. Use the Stanford starter and native Python for the full assignment tests and corpus runs.

Drag across text to select it. Click a line number or triple-click the text to select a whole line, including its line break. Drag up or down over the line numbers to select several lines.

| Shortcut on Mac | Action |
| --- | --- |
| ⌘ Enter | Run the active Python script in a fresh namespace |
| Shift Enter | Run the selected text or current line in the console |
| ⌘ S | Save now |
| ⌘ F | Search the current file |
| ⌘ B | Toggle the explorer |
| Ctrl + backtick | Toggle the console |

Use Ctrl in place of ⌘ on other platforms.

## Local files and runtime

- The editor autosaves scripts and responses to `../work/answers/`. This directory is Git-ignored. File names can contain letters, numbers, hyphens and underscores with a `.py`, `.md` or `.txt` extension. Files are limited to 1 MiB. A conflicting disk edit produces a warning and the option to save a separate copy.
- The initial script and worksheet are created only if missing. The course starter, tests, old code and datasets stay outside the editable directory.
- Python runs in a Pyodide web worker with a transient filesystem. Only text you save through the editor goes to disk. The selected script is sent as text. Other local files, native packages, shell commands, interactive `input()` and GPU access are unavailable in this console. Use native Python for the full course assignments.
- Runs stop after 30 seconds. **Stop** and **Restart Python** reset the interpreter. Console history and variables are temporary. Record important observations in the worksheet.
- JavaScript, fonts and the Python runtime are served locally after installation. Links to the handout use the local copy when present and otherwise point to Stanford's repository. The editor never submits coursework.
