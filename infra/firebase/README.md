# Firebase project for syft's WebRTC mode

In WebRTC mode, syft clients send their messages peer to peer. To find each
other, they use a Firebase project:

- The Realtime Database holds the peer requests, the list of peers that each
  user accepts (`acl/`), the key records, the peer info, and the signals: a
  hello when a client comes online, and the offers and answers of WebRTC.
  Each client reads its own signals as one stream. `database.rules.json`
  controls who reads and writes each path: a client can send signals only to
  a user who accepted it.
- Firebase Authentication signs each user in with Google. Google signs an ID
  token whose nonce commits to the key bundle of the user. The key record of
  a user holds the bundle and the pk_token: that ID token with a GQ signature
  in place of Google's. Before a peer uses the bundle, it checks that the
  bundle belongs to the email. Even the admins of the project cannot swap a
  bundle (OpenPubkey).
- The GQ signature proves that Google signed the token, but Firebase does not
  accept a pk_token as a sign-in. So a client publishes its key record at
  once.
- The Cloud Function `turn_credentials` gives signed-in users TURN
  credentials from Cloudflare that work for 4 hours. TURN relays the traffic
  of two peers that cannot connect directly.

No server or VM of your own takes part.

OpenMined runs a project, and gives its project ID and web API key to its
users. An org that wants its own project sets it up as below.

## Set up a project

You need Node.js, the Firebase CLI (`npm install -g firebase-tools`), and
Python 3.12 with `uv`.

1. In the [Firebase console](https://console.firebase.google.com), create a
   project. Upgrade it to the Blaze plan, because Cloud Functions need it.
2. Create a Realtime Database in `us-central1`, in locked mode. The deploy
   below replaces its rules.
3. Set up the sign-in with Google:
   - In Authentication, open "Sign-in method". Add the "Google" provider,
     turn it on, select the support email, and save.
   - In the [Google Cloud console](https://console.cloud.google.com), open
     "APIs & Services", then "Credentials". Open the OAuth client "Web client
     (auto created by Google Service)". Add `http://localhost` to its
     "Authorized redirect URIs", and save.
   - In "Google Auth Platform", open "Audience". If the publishing status is
     "Testing", publish the app, so that each Google account can sign in. The
     scopes `openid` and `email` need no verification.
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

6. Give each user the project ID and the web API key, with your instructions
   and never in versioned source. Both are in the project settings, on the
   "General" tab. If the API key field is empty, add a web app to the
   project.

## Log in as a user

Set the project ID and the web API key that the project owner gave you,
before syft is imported:

```bash
export SYFT_FIREBASE_PROJECT_ID=<project-id>
export SYFT_FIREBASE_API_KEY=<web-api-key>
```

```python
import syft as sy

client = sy.login_do(email, webrtc=True)
```

The first login on a machine shows the address of a Google consent page.
Open it, and sign in with the Google account of the email. Google then sends
the browser to a page at `http://localhost` that does not load. Paste the
address of that page into the notebook. syft saves the session, so the next
login asks nothing.

Peers check a key record with the keys that Google lists. When Google no
longer lists the key that signed the pk_token, new peers cannot check the
record until the user logs in again. That login asks for a new consent. A
client that runs for weeks with no login keeps the old record.

## Run on the emulators

For tests, the Firebase emulators replace the project:

```bash
npx firebase-tools@15.35.0 emulators:start --only auth,database --project demo-syft
```

A `WebRTCConfig` with `firebase_emulator_host` points a client at them:

```python
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig

webrtc = WebRTCConfig(
    firebase_project_id="demo-syft",
    firebase_api_key="any-key",
    firebase_emulator_host="127.0.0.1",
)
```

The Auth emulator shows no Google consent page, and a login checks each
pk_token with the keys that Google lists. So only the tests sign in on the
emulators: `sign_in` in `tests/integration/webrtc/firebase_emulators.py` uses
a stand-in for Google, and the tests check pk_tokens with its key.

The emulators run no Cloud Function, so clients get no ICE servers. Peers on
one machine need none. The emulators need Java 21 or later.
