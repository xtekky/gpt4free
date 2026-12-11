# Phone-sent audio transcription fix

Phone-sent voice notes and audio files were not transcribed when sent outside
the bridge's control chats. `handleMessage()` in `src/index.js` discarded all
own-account messages (`fromMe`) that were not in a control chat or a
note-to-self chat before the audio handler could see them.

## Changes

- Added `acceptsSelfMessage()` to allow own-account audio through the
  from-message filter while keeping text and commands restricted.
- Audio from the phone in any chat is now transcribed by the existing
  `enqueueTranscription()` path.
- The transcript is posted to the same chat unless a reply chat is explicitly
  configured.
- Updated `README.md` to document phone-sent audio behavior.
- Added a regression test in `test/stt-outgoing.test.js`.

## Verification

All 87 tests in the ws-bridge project pass (`npm test`).

Note: this relies on WhatsApp Web delivering the outgoing message event. The
polling fallback still only checks configured control chats.
