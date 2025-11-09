This project aims to build a deep neural network (DNN) powered scream detection system that can automatically analyze audio input and classify whether it is a scream or not a scream. If a scream is detected, the system will trigger an alert mechanism to notify the user’s predefined emergency contacts via email and push notifications, along with the location details of the incident.

Key Features:
1. Audio Classification
Train a DNN model to detect screams from recorded audio clips.
Input: Microphone or uploaded audio file.
Output: Scream or Not Scream.

2. Emergency Alert System
User provides 3 predefined emergency contacts (email + phone).
When a scream is detected:
Send alert messages (email + push notifications).
Attach real-time location (GPS coordinates) of the user.

3. Web Application (Flask-based)
User authentication & profile management.
Settings page to configure emergency contacts.
Dashboard to show detection logs (date, time, location, alert status).
Works on desktop & mobile browsers.

4. Deployment
Frontend: Hosted on Netlify for free.
Backend (Flask + ML model): Hosted on Render/Heroku.
Integration between frontend & backend using REST APIs.

5. Tech Stack
Machine Learning / AI: Python, TensorFlow / PyTorch, Librosa (audio processing)
Backend: Flask (REST API for detection & alerts)
Frontend: HTML, CSS, JavaScript (mobile-friendly UI)
Database: SQLite / PostgreSQL (store users, contacts, logs)


Deployment:
Frontend → Netlify
Backend → Render / Heroku
Notifications & Email: SMTP (Gmail API), Firebase Cloud Messaging (for push notifications)
Workflow
User signs up & adds 3 emergency contacts.
Audio is captured (live mic input or uploaded).
Audio is preprocessed using Librosa & passed to trained DNN model.
Model predicts:
Not a scream → Log result.
Scream detected → Trigger alert system.
Emergency contacts receive:
Email alert with details & location.
Push notification if mobile app/browser is active.
Logs are stored for later review.
