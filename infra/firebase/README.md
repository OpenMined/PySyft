# Firebase project for syft's WebRTC mode

In WebRTC mode, syft clients send their messages peer to peer. To find each
other, they use a Firebase project:

- The Realtime Database holds the peer requests, the list of peers that each
  user accepts (`acl/`), the peer list of each user with its decisions and
  pinned key bundles (`peers/`, readable only by its owner), the key bundles,
  the peer info, and the signals: a
  hello when a client comes online, and the offers and answers of WebRTC.
  Each client reads its own signals as one stream. `database.rules.json`
  controls who reads and writes each path: a client can send signals only to
  a user who accepted it.
- Firebase Authentication proves the email of each user, with a sign-in link
  that it sends to the email. A user needs no Google account.
- The Cloud Function `turn_credentials` gives TURN credentials from
  Cloudflare, which work for 4 hours, to each signed-in user who accepts at
  least one peer. TURN relays the traffic of two peers that cannot connect
  directly.

A client connects to a peer directly, with Google's public STUN server. The
TURN relay is off by default, so that no client uses it by accident. A login
with `use_webrtc_turn_relay=True` turns it on. Of two peers, the one whose email
sorts first starts the connection, and only its flag counts, so both peers should
pass it. When no direct channel opens within 10 seconds, that peer connects again
through the relay, and its log says which path each connection uses.

No server or VM of your own takes part.

OpenMined runs a project, and syft uses it by default. An org that wants its
own project sets it up as below.

## Set up a project

You need Node.js, the Firebase CLI (`npm install -g firebase-tools`), and
Python 3.12 with `uv`.

1. In the [Firebase console](https://console.firebase.google.com), create a
   project. Upgrade it to the Blaze plan, because Cloud Functions need it.
2. Create a Realtime Database in `us-central1`, in locked mode. The deploy
   below replaces its rules.
3. In Authentication, open "Sign-in method". Turn on "Email/Password", and
   in it "Email link (passwordless sign-in)". The console asks for more steps
   for apps; syft needs none of them.
4. In the Cloudflare dashboard, create a Realtime TURN key. Keep its token ID
   and its API token.
5. In this folder, install the function's dependencies, store the Cloudflare
   values as secrets, and deploy:

   ```bash
   uv venv functions/venv --python 3.12
   uv pip install --python functions/venv/bin/python -r functions/requirements.txt
   firebase login
   firebase functions:secrets:set CLOUDFLARE_TURN_KEY_ID --project <project-id>
   firebase functions:secrets:set CLOUDFLARE_TURN_KEY_API_TOKEN --project <project-id>
   firebase deploy --only database,functions --project <project-id> --force
   ```

   `--force` sets a cleanup policy that deletes old images of the function.

6. Give each user the project ID and the web API key. Both are in the project
   settings, on the "General" tab. If the API key field is empty, add a web
   app to the project. The web API key is no secret: it only identifies the
   project. In the Google Cloud console, restrict the key to the Identity
   Toolkit API and the Token Service API, the only APIs that syft calls with
   it.

## Log in as a user

With OpenMined's project, a login needs no setting. For another project, set
the project ID and the web API key that its owner gave you:

```bash
export SYFT_FIREBASE_PROJECT_ID=<project-id>
export SYFT_FIREBASE_API_KEY=<web-api-key>
```

```python
import syft as sy

client = sy.login_do(email, webrtc_only=True)
```

`webrtc_only=True` sends messages over WebRTC and peers through this project,
with no Google Drive. `webrtc_with_drive=True` does the same, but keeps
the stores and the datasets on Google Drive, so it also needs a Drive login.

The first login on a machine sends a sign-in link to the email. Copy the
link from the email, and paste it into the notebook. syft saves the session,
so the next login asks nothing.

## Run on the emulators

For development and tests, the Firebase emulators replace the project:

```bash
npx firebase-tools@15.35.0 emulators:start --only auth,database --project demo-syft
```

```bash
export SYFT_FIREBASE_PROJECT_ID=demo-syft
export SYFT_FIREBASE_API_KEY=any-key
export SYFT_FIREBASE_EMULATOR_HOST=127.0.0.1
```

```python
client = sy.login_do(email, webrtc_only=True)
```

The emulators run no Cloud Function, so clients get no ICE servers. Peers on
one machine need none. The emulators need Java 21 or later.
