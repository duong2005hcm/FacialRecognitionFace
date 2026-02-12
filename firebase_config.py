"""
Firebase authentication helpers used by the admin login screen.

This module exposes the shared firebase/pyrebase client together with a
small helper around `sign_in_with_email_and_password` so other modules
can easily validate credentials before opening the admin panel.
"""

from __future__ import annotations

from typing import Any, Dict

import pyrebase
from requests import exceptions as requests_exceptions


firebase_config = {
    "apiKey": "AIzaSyD_exhiGp1mUZAhaYV8l1lLy8fpX-767yk",
    "authDomain": "facereconize-51675.firebaseapp.com",
    "databaseURL": "https://facereconize-51675-default-rtdb.firebaseio.com",
    "projectId": "facereconize-51675",
    "storageBucket": "facereconize-51675.appspot.com",
    "messagingSenderId": "58031825758",
    "appId": "1:58031825758:web:7af37c67143d38c0d525cf",
    "measurementId": "G-D59WZS2S6X",
}

firebase = pyrebase.initialize_app(firebase_config)
auth = firebase.auth()


class FirebaseLoginError(RuntimeError):
    """Raised when Firebase rejects the provided credentials."""


def _extract_error_message(err: requests_exceptions.HTTPError) -> str:
    """Try to convert Firebase's verbose error payload into a short message."""
    default_message = "Unable to sign in to Firebase. Please try again."
    response = getattr(err, "response", None)
    if response is None:
        return default_message

    try:
        data = response.json()
    except Exception:
        text = getattr(response, "text", "") or ""
        return text or default_message

    return data.get("error", {}).get("message", default_message)


def login(email: str, password: str) -> Dict[str, Any]:
    """
    Authenticate the given email/password against Firebase.

    Returns the Firebase user payload on success and raises FirebaseLoginError
    on invalid credentials or ValueError if the input is missing.
    """
    if not email or not password:
        raise ValueError("Email and password are required.")

    try:
        return auth.sign_in_with_email_and_password(email, password)
    except requests_exceptions.HTTPError as err:
        raise FirebaseLoginError(_extract_error_message(err)) from err
