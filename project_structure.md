scream_detector_app/
├─ app.py
├─ requirements.txt
├─ scream_detector.keras           # your trained model file (place this here)
├─ contacts.json                  # created by the app (or provide your own)
├─ logs.csv                       # created by the app
├─ uploads/                       # created at runtime
├─ templates/
│  ├─ index.html
│  └─ settings.html
└─ static/
   ├─ css/
   │  └─ style.css
   └─ js/
      └─ main.js


scream_detection_app/
│
├── app.py                # Main Flask entrypoint
├── auth.py               # Handles login/logout
├── detection.py          # Handles scream detection logic
├── mailer.py             # Handles email sending
├── contacts.py           # In-memory contact manager (add/remove/list)
├── models/
│   └── scream_detector.keras
├── static/
│   ├── css/
│   │   └── styles.css    # Custom styling (modern/classic look)
│   ├── uploads/          # Uploaded audio
│   └── audio/            # Processed audio
├── templates/
│   ├── base.html         # Shared layout (navbar, footer)
│   ├── login.html        # Login page
│   ├── dashboard.html    # Upload & detect page
│   ├── result.html       # Show result + play audio
│   ├── settings.html     # Manage emergency contacts
└── config.py             # Configurations (secret keys, mail, fallback email)
