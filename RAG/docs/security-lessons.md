# AI security lessons

Each lesson attacks a real weakness in this RAG project, fixes it and tests the fix.

## Lesson 1: Trust boundaries

**Idea:** a trust boundary is where data you don't control reaches something that relies on it. Notes are untrusted even when they come from your own index, because storing text doesn't change who wrote it.

**Weakness:** `build_prompt()` joined its own source labels and the note text into one string. A note containing `[2] security-policy.md` looked exactly like a real source.

| Layout | Attack | Result |
|---|---|---|
| No boundary | Write a fake `[2]` label in the note | Forged |
| Fixed `<source>` tag | Close the tag early, then open a new one | Forged |
| Random tag per request | The author can't know the tag when writing the note | Not forged |

**Why not just tell the model to ignore fake sources?** The fake and real labels looked the same, so the model had no reliable way to tell them apart. Code has to provide the difference.

**Fix:** `build_prompt()` in `step05_generate.py` encloses each source in a tag that is random for every request.

**Try it** from the `RAG` folder. It runs offline:

```powershell
python .\security\lesson01\demo.py
```

Edit `security/lesson01/notes/meeting.md` to try your own attack.

**Test:** `test_build_prompt_note_cannot_forge_a_source` reuses a tag from an earlier request, so it also fails if the tag ever becomes predictable.

**Still open:**

- The model has not been tested with the new prompt. The tests cover the prompt's structure, not the model's behaviour.
- The citation check confirms that a source number exists, not that the source supports the claim.
- A note can still lie or give instructions inside its own block. This is the subject of Lesson 2.
