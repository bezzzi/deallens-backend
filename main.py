"""
DealLens Backend API
Handles auth, subscription validation, and memo extraction.
All Anthropic API calls go through here — users never see your key.

Stack: FastAPI + SQLite (via SQLModel) + Stripe + Anthropic
"""

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr
from typing import Optional
import os, hashlib, secrets, time, json, re
from datetime import datetime, timedelta
import sqlite3

# ── Optional imports (graceful if missing during dev) ─────────────────────────
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    import stripe
    stripe.api_key = os.getenv("STRIPE_SECRET_KEY", "")
    STRIPE_AVAILABLE = True
except ImportError:
    STRIPE_AVAILABLE = False

try:
    import jwt as pyjwt
    JWT_AVAILABLE = True
except ImportError:
    JWT_AVAILABLE = False

# ── Config ────────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY    = os.getenv("ANTHROPIC_API_KEY", "")
JWT_SECRET           = os.getenv("JWT_SECRET", secrets.token_hex(32))
STRIPE_SECRET_KEY    = os.getenv("STRIPE_SECRET_KEY", "")
STRIPE_WEBHOOK_SECRET= os.getenv("STRIPE_WEBHOOK_SECRET", "")
STRIPE_PRICE_ID      = os.getenv("STRIPE_PRICE_ID", "")  # Your monthly subscription price ID
DB_PATH              = os.getenv("DB_PATH", "deallens.db")
FRONTEND_URL         = os.getenv("FRONTEND_URL", "*")

app = FastAPI(title="DealLens API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten in production to your Netlify URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer()

# ── Database ──────────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id            TEXT PRIMARY KEY,
            email         TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at    TEXT NOT NULL,
            stripe_customer_id    TEXT,
            stripe_subscription_id TEXT,
            subscription_status   TEXT DEFAULT 'inactive',
            subscription_end      TEXT,
            memos_this_month      INTEGER DEFAULT 0,
            memo_month_reset      TEXT
        );

        CREATE TABLE IF NOT EXISTS sessions (
            token      TEXT PRIMARY KEY,
            user_id    TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS memo_log (
            id         TEXT PRIMARY KEY,
            user_id    TEXT NOT NULL,
            filename   TEXT,
            processed_at TEXT NOT NULL,
            fields_found INTEGER DEFAULT 0,
            status     TEXT DEFAULT 'success'
        );
    """)
    conn.commit()
    conn.close()

init_db()

# ── Auth helpers ──────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 260000)
    return f"{salt}:{h.hex()}"

def verify_password(password: str, stored: str) -> bool:
    try:
        salt, h = stored.split(":")
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 260000)
        return candidate.hex() == h
    except Exception:
        return False

def create_token(user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    expires = (datetime.utcnow() + timedelta(days=30)).isoformat()
    conn = get_db()
    conn.execute(
        "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
        (token, user_id, datetime.utcnow().isoformat(), expires)
    )
    conn.commit()
    conn.close()
    return token

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    token = credentials.credentials
    conn = get_db()
    row = conn.execute(
        "SELECT s.user_id, s.expires_at, u.* FROM sessions s JOIN users u ON s.user_id = u.id WHERE s.token = ?",
        (token,)
    ).fetchone()
    conn.close()

    if not row:
        raise HTTPException(status_code=401, detail="Invalid or expired session")
    if datetime.fromisoformat(row["expires_at"]) < datetime.utcnow():
        raise HTTPException(status_code=401, detail="Session expired — please log in again")

    return dict(row)

def require_active_subscription(user: dict = Depends(get_current_user)):
    if user["subscription_status"] not in ("active", "trialing"):
        raise HTTPException(
            status_code=402,
            detail="No active subscription. Please subscribe at deallens.app/subscribe"
        )
    return user

# ── Request / response models ─────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class ExtractRequest(BaseModel):
    pdf_text: str       # Text extracted client-side from PDF.js
    columns:  list[dict]  # [{header, mappedKey, type}]
    filename: Optional[str] = "memo.pdf"

# ── Routes: Auth ──────────────────────────────────────────────────────────────

@app.post("/auth/register")
def register(req: RegisterRequest):
    if len(req.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters")

    user_id = secrets.token_hex(16)
    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO users (id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (user_id, req.email.lower().strip(), hash_password(req.password), datetime.utcnow().isoformat())
        )
        conn.commit()
        conn.close()
    except sqlite3.IntegrityError:
        raise HTTPException(400, "An account with this email already exists")

    token = create_token(user_id)
    return {"token": token, "message": "Account created"}


@app.post("/auth/login")
def login(req: LoginRequest):
    conn = get_db()
    row = conn.execute(
        "SELECT * FROM users WHERE email = ?", (req.email.lower().strip(),)
    ).fetchone()
    conn.close()

    if not row or not verify_password(req.password, row["password_hash"]):
        raise HTTPException(401, "Incorrect email or password")

    token = create_token(row["id"])
    return {
        "token": token,
        "email": row["email"],
        "subscription_status": row["subscription_status"],
    }


@app.get("/auth/me")
def me(user: dict = Depends(get_current_user)):
    return {
        "email": user["email"],
        "subscription_status": user["subscription_status"],
        "memos_this_month": user["memos_this_month"],
    }


@app.post("/auth/logout")
def logout(credentials: HTTPAuthorizationCredentials = Depends(security)):
    conn = get_db()
    conn.execute("DELETE FROM sessions WHERE token = ?", (credentials.credentials,))
    conn.commit()
    conn.close()
    return {"message": "Logged out"}

# ── Routes: Subscription ──────────────────────────────────────────────────────

@app.post("/subscription/create-checkout")
def create_checkout(user: dict = Depends(get_current_user)):
    """Creates a Stripe checkout session for the user to subscribe."""
    if not STRIPE_AVAILABLE:
        raise HTTPException(500, "Stripe not configured")

    # Create or retrieve Stripe customer
    conn = get_db()
    if not user.get("stripe_customer_id"):
        customer = stripe.Customer.create(email=user["email"])
        conn.execute("UPDATE users SET stripe_customer_id = ? WHERE id = ?",
                     (customer.id, user["id"]))
        conn.commit()
        customer_id = customer.id
    else:
        customer_id = user["stripe_customer_id"]
    conn.close()

    session = stripe.checkout.Session.create(
        customer=customer_id,
        payment_method_types=["card"],
        line_items=[{"price": STRIPE_PRICE_ID, "quantity": 1}],
        mode="subscription",
        success_url=f"{FRONTEND_URL}/success?session_id={{CHECKOUT_SESSION_ID}}",
        cancel_url=f"{FRONTEND_URL}/cancelled",
        metadata={"user_id": user["id"]},
    )
    return {"checkout_url": session.url}


@app.post("/subscription/webhook")
async def stripe_webhook(request):
    """Stripe calls this when subscription status changes."""
    from fastapi import Request
    payload = await request.body()
    sig = request.headers.get("stripe-signature")

    try:
        event = stripe.Webhook.construct_event(payload, sig, STRIPE_WEBHOOK_SECRET)
    except Exception:
        raise HTTPException(400, "Invalid webhook signature")

    conn = get_db()

    if event["type"] in ("customer.subscription.created", "customer.subscription.updated"):
        sub = event["data"]["object"]
        customer_id = sub["customer"]
        status = sub["status"]
        end = datetime.fromtimestamp(sub["current_period_end"]).isoformat()
        conn.execute(
            "UPDATE users SET subscription_status=?, stripe_subscription_id=?, subscription_end=? WHERE stripe_customer_id=?",
            (status, sub["id"], end, customer_id)
        )

    elif event["type"] == "customer.subscription.deleted":
        sub = event["data"]["object"]
        conn.execute(
            "UPDATE users SET subscription_status='cancelled' WHERE stripe_customer_id=?",
            (sub["customer"],)
        )

    conn.commit()
    conn.close()
    return {"received": True}


@app.get("/subscription/status")
def subscription_status(user: dict = Depends(get_current_user)):
    return {
        "status": user["subscription_status"],
        "end":    user.get("subscription_end"),
        "memos":  user.get("memos_this_month", 0),
    }

# ── Routes: Core extraction ───────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a UK commercial property investment analyst.
Extract structured data from property investment memos.
Return ONLY valid JSON — no markdown, no explanation.
For each field return: {"value": <extracted value or null>, "confidence": "high"|"medium"|"low"|"absent"}
- "high" = explicitly stated in the document
- "medium" = calculated or inferred from other figures  
- "low" = educated guess
- "absent" = not found anywhere in the document
Rules:
- Yields as percentage numbers: 5.5 not 0.055
- Currency: numbers only, no £ or commas (1500000 not £1,500,000)
- Lease terms: decimal years (3 years 6 months = 3.5)
- Tenants: comma-separated string"""

KNOWN_FIELDS = {
    "property": "property_name", "property name": "property_name", "asset": "property_name",
    "address": "address", "location": "location", "town": "location", "city": "location",
    "postcode": "postcode", "region": "region", "county": "region",
    "use class": "use_class", "use": "use_class",
    "type": "asset_type", "asset type": "asset_type", "sector": "asset_type",
    "tenure": "tenure",
    "sqft": "floor_area_sqft", "sq ft": "floor_area_sqft", "gia": "floor_area_sqft",
    "sqm": "floor_area_sqm", "sq m": "floor_area_sqm",
    "tenant": "tenants", "tenants": "tenants", "occupier": "tenants",
    "covenant": "tenant_covenant",
    "units": "number_of_units",
    "passing rent": "passing_rent_pa", "current rent": "passing_rent_pa", "rent pa": "passing_rent_pa",
    "erv": "erv_pa", "estimated rental value": "erv_pa",
    "walt": "walt_years", "wault": "walt_years",
    "walb": "walb_years",
    "price": "asking_price", "asking price": "asking_price", "guide price": "asking_price",
    "agreed price": "agreed_price", "sale price": "agreed_price",
    "price psf": "price_psf", "£ psf": "price_psf",
    "niy": "net_initial_yield", "net initial yield": "net_initial_yield",
    "reversionary yield": "reversionary_yield", "rev yield": "reversionary_yield",
    "equivalent yield": "equivalent_yield",
    "noi": "noi", "net operating income": "noi",
    "occupancy": "occupancy_rate", "void": "occupancy_rate",
    "capex": "capex_required",
    "epc": "epc_rating", "epc rating": "epc_rating",
    "vendor": "vendor", "seller": "vendor",
    "agent": "agent", "selling agent": "agent",
    "date": "memo_date", "memo date": "memo_date",
    "notes": "notes", "comments": "notes",
}


@app.post("/extract")
def extract(req: ExtractRequest, user: dict = Depends(require_active_subscription)):
    """
    Main extraction endpoint.
    Receives PDF text + column headers, returns extracted field values.
    All Anthropic API calls happen here — your key never leaves the server.
    """
    if not ANTHROPIC_AVAILABLE:
        raise HTTPException(500, "Anthropic library not installed on server")
    if not ANTHROPIC_API_KEY:
        raise HTTPException(500, "ANTHROPIC_API_KEY not configured on server")
    if len(req.pdf_text.strip()) < 100:
        raise HTTPException(400, "PDF text too short — may be a scanned image PDF")

    # Build field extraction list
    field_descriptions = "\n".join(
        f'"{c["mappedKey"]}": Extract value for column "{c["header"]}"'
        for c in req.columns
    )

    user_prompt = f"""Extract property investment data from this memo.

Fields to extract:
{field_descriptions}

Return a single JSON object where each key maps to {{"value": ..., "confidence": ...}}

DOCUMENT:
---
{req.pdf_text[:14000]}
---"""

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    response = client.messages.create(
        model="claude-opus-4-20250514",
        max_tokens=3000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    raw = response.content[0].text.strip()
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        extracted = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(500, "AI returned malformed JSON — please try again")

    # Log the memo
    fields_found = sum(1 for v in extracted.values()
                       if isinstance(v, dict) and v.get("confidence") not in ("absent", None))
    conn = get_db()
    conn.execute(
        "INSERT INTO memo_log (id, user_id, filename, processed_at, fields_found) VALUES (?, ?, ?, ?, ?)",
        (secrets.token_hex(8), user["id"], req.filename, datetime.utcnow().isoformat(), fields_found)
    )
    # Reset monthly counter if new month
    now = datetime.utcnow()
    reset_month = user.get("memo_month_reset", "")
    if not reset_month or reset_month[:7] != now.isoformat()[:7]:
        conn.execute("UPDATE users SET memos_this_month=1, memo_month_reset=? WHERE id=?",
                     (now.isoformat(), user["id"]))
    else:
        conn.execute("UPDATE users SET memos_this_month=memos_this_month+1 WHERE id=?",
                     (user["id"],))
    conn.commit()
    conn.close()

    return {"data": extracted, "fields_found": fields_found}


# ── Admin routes (protect these in production with an admin key) ───────────────

@app.get("/admin/users")
def admin_users(key: str = ""):
    if key != os.getenv("ADMIN_KEY", "changeme"):
        raise HTTPException(403, "Forbidden")
    conn = get_db()
    rows = conn.execute(
        "SELECT id, email, subscription_status, memos_this_month, created_at FROM users ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/admin/stats")
def admin_stats(key: str = ""):
    if key != os.getenv("ADMIN_KEY", "changeme"):
        raise HTTPException(403, "Forbidden")
    conn = get_db()
    total_users   = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    active_subs   = conn.execute("SELECT COUNT(*) FROM users WHERE subscription_status='active'").fetchone()[0]
    total_memos   = conn.execute("SELECT COUNT(*) FROM memo_log").fetchone()[0]
    memos_today   = conn.execute("SELECT COUNT(*) FROM memo_log WHERE processed_at LIKE ?",
                                 (datetime.utcnow().strftime("%Y-%m-%d") + "%",)).fetchone()[0]
    conn.close()
    return {
        "total_users":  total_users,
        "active_subscribers": active_subs,
        "total_memos_processed": total_memos,
        "memos_today":  memos_today,
    }


@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
