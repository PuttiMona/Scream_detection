import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Suppress oneDNN warnings
import streamlit as st
import tempfile
import json
import requests
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import numpy as np
import librosa
import tensorflow as tf
from streamlit_geolocation import streamlit_geolocation

# Configuration
GMAIL_USER = "puttimona01@gmail.com"  # Your Gmail
GMAIL_PASS = "bbggrxmbhqnjrbmx"       # Your Gmail App Password

# Simple contacts storage
CONTACTS_FILE = "contacts.json"

def get_all_emails():
    if os.path.exists(CONTACTS_FILE):
        with open(CONTACTS_FILE, 'r') as f:
            contacts = json.load(f)
        return [c["email"] for c in contacts]
    return []

def get_contacts():
    if os.path.exists(CONTACTS_FILE):
        with open(CONTACTS_FILE, 'r') as f:
            return json.load(f)
    return []

def add_contact(name, email):
    contacts = get_contacts()
    contacts.append({"name": name, "email": email})
    with open(CONTACTS_FILE, 'w') as f:
        json.dump(contacts, f, indent=4)

def get_nearest_landmark(lat, lon):
    url = f"https://nominatim.openstreetmap.org/reverse?format=json&lat={lat}&lon={lon}"
    headers = {'User-Agent': 'ScreamDetectionApp/1.0'}
    try:
        response = requests.get(url, headers=headers)
        data = response.json()
        return data.get('display_name', 'Unknown location')
    except:
        return 'Unable to fetch landmark'

def send_alert_email(sender, password, subject, body, receivers):
    message = MIMEMultipart("alternative", None, [MIMEText(body, 'html')])
    message['Subject'] = subject
    message['From'] = sender
    message['To'] = ", ".join(receivers)
    
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.ehlo()
        server.starttls()
        server.login(sender, password)
        server.sendmail(sender, receivers, message.as_string())
        server.quit()
        return True
    except Exception as e:
        st.error(f"Failed to send email: {e}")
        return False

# Load pre-trained DNN model
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('scream_detector.keras')
        return model
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=22050)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        return mfccs_scaled
    except Exception as e:
        st.error(f"Error extracting features: {e}")
        return None

def predict_scream(file_path):
    model = load_model()
    if model is None:
        return "error"
    features = extract_features(file_path)
    if features is None:
        return "error"
    features = features.reshape(1, -1)
    prediction = model.predict(features)
    # Model outputs 2 units (softmax); assume index 1 is "scream" class
    return "scream" if prediction[0][1] > prediction[0][0] else "no_scream"

# Session state for login
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

# Login page
if not st.session_state.logged_in:
    st.title("Login to Scream Detection App")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if username == "user123" and password == "password123":
            st.session_state.logged_in = True
            st.success("Logged in successfully!")
            st.rerun()
        else:
            st.error("Invalid credentials!")
    st.stop()

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choose a page", ["Dashboard", "Settings"])

# Get location once (shared across pages if needed)
if 'location' not in st.session_state:
    st.session_state.location = None

if page == "Dashboard":
    st.title("Scream Detection Dashboard")
    
    # Get user location
    location = streamlit_geolocation()
    if location and location.get('latitude') and location.get('longitude'):
        st.session_state.location = location
        lat = location['latitude']
        lon = location['longitude']
        landmark = get_nearest_landmark(lat, lon)
        st.info(f"Current Location: {lat:.6f}, {lon:.6f} | Nearest Landmark: {landmark}")
    else:
        st.warning("📍 Please grant location permission for accurate alerts. Using approximate location if available.")
        lat, lon, landmark = None, None, None
    
    # Emergency button
    if st.button("🚨 Emergency Call"):
        st.markdown("[Click to Call Emergency Services](tel:+911)")  # Adjust number for your region
    
    # Audio recording and upload columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Record Audio")
        audio_bytes = st.audio_input("Click to record a scream or sound")
        if audio_bytes:
            st.audio(audio_bytes)
            if st.button("🔍 Detect Scream (Recorded)"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                    tmp_file.write(audio_bytes.getvalue())
                    tmp_path = tmp_file.name
                
                prediction = predict_scream(tmp_path)
                os.unlink(tmp_path)
                
                if prediction == "scream":
                    emails = get_all_emails()
                    body = f"""
                    <html>
                        <body>
                            <h2>🚨 Scream Detected!</h2>
                            <p>A scream was detected in real-time.</p>
                            <p><strong>Location:</strong> {lat:.6f}, {lon:.6f} if available</p>
                            <p><strong>Nearest Landmark:</strong> {landmark}</p>
                            <p>Please check immediately!</p>
                        </body>
                    </html>
                    """
                    send_alert_email(
                        GMAIL_USER,
                        GMAIL_PASS,
                        subject="🚨 Scream Detected - Emergency Alert!",
                        body=body,
                        receivers=emails
                    )
                    st.success("✅ Scream detected! Email alerts sent with location.")
                else:
                    st.info("ℹ️ No scream detected. No emails sent.")
    
    with col2:
        st.subheader("Upload Audio File")
        uploaded_file = st.file_uploader("Choose an audio file", type=['wav', 'mp3', 'm4a'])
        if uploaded_file:
            st.audio(uploaded_file)
            if st.button("🔍 Detect Scream (Uploaded)"):
                suffix = os.path.splitext(uploaded_file.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                prediction = predict_scream(tmp_path)
                os.unlink(tmp_path)
                
                if prediction == "scream":
                    emails = get_all_emails()
                    body = f"""
                    <html>
                        <body>
                            <h2>🚨 Scream Detected!</h2>
                            <p>A scream was detected in the uploaded audio.</p>
                            <p><strong>Location:</strong> {lat:.6f}, {lon:.6f} if available</p>
                            <p><strong>Nearest Landmark:</strong> {landmark}</p>
                            <p>Please check immediately!</p>
                        </body>
                    </html>
                    """
                    send_alert_email(
                        GMAIL_USER,
                        GMAIL_PASS,
                        subject="🚨 Scream Detected - Emergency Alert!",
                        body=body,
                        receivers=emails
                    )
                    st.success("✅ Scream detected! Email alerts sent with location.")
                else:
                    st.info("ℹ️ No scream detected. No emails sent.")

elif page == "Settings":
    st.title("Settings - Manage Contacts")
    
    st.subheader("Add New Contact")
    with st.form("add_contact_form"):
        name = st.text_input("Contact Name")
        email = st.text_input("Email Address")
        submitted = st.form_submit_button("Add Contact")
        if submitted and email:
            add_contact(name, email)
            st.success(f"Contact {name} added successfully!")
            st.rerun()
    
    st.subheader("Saved Contacts")
    contacts = get_contacts()
    if contacts:
        for contact in contacts:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"**{contact['name']}**: {contact['email']}")
            with col2:
                if st.button("Remove", key=f"remove_{contact['email']}"):
                    contacts = [c for c in contacts if c['email'] != contact['email']]
                    with open(CONTACTS_FILE, 'w') as f:
                        json.dump(contacts, f, indent=4)
                    st.success("Contact removed!")
                    st.rerun()
    else:
        st.info("No contacts added yet. Add some to receive alerts.")

# Logout
if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.location = None
    st.rerun()
