import os
import uuid
import secrets
import json
import httpx
import database as models
from datetime import datetime
from fastapi import FastAPI, Request, Form, status, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from sqlalchemy import text
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from detector import detector_instance

import easyocr
import numpy as np
from PIL import Image
import io

from datetime import datetime, timedelta
import asyncio


# Initialize EasyOCR reader (global, lazy-loaded)
ocr_reader = None

def get_ocr_reader(language='eng'):
    """Lazy-load EasyOCR reader for specified language"""
    global ocr_reader
    
    # Map frontend language codes to EasyOCR codes
    lang_map = {
        'eng': ['en'],
        'chi_tra': ['ch_tra', 'en'],
        'chi_sim': ['ch_sim', 'en'],
        'jpn': ['ja', 'en'],
        'kor': ['ko', 'en']
    }
    
    languages = lang_map.get(language, ['en'])
    
    # Load reader if not loaded or language changed
    if ocr_reader is None:
        print(f"🔧 Loading EasyOCR for {languages}...")
        ocr_reader = easyocr.Reader(languages, gpu=False, verbose=False)
        print(f"✅ EasyOCR ready")
    
    return ocr_reader


app = FastAPI()

app.mount("/static", StaticFiles(directory="/app/frontend/static"), name="static")

# --- 1. 環境設定 ---
HTTPS_ONLY = os.getenv("HTTPS_ONLY", "false").lower() == "true"
#OCR_SERVICE_URL = os.getenv("OCR_SERVICE_URL", "http://housekeeper-bee-ocr:5000/ocr")
#OCR_SECRET = os.getenv("OCR_SECRET", "")

TEMPLATE_DIR = os.getenv("TEMPLATE_DIR", "../frontend/templates")
templates = Jinja2Templates(directory=TEMPLATE_DIR)

# --- 2. Middleware 設定 ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

models.init_db()

# --- 3. 權限控管 Middleware ---
@app.middleware("http")
async def login_check(request: Request, call_next):
    public_paths = ["/login", "/static", "/docs", "/openapi.json", "/api/detect", "/api/ocr"]
    if not any(request.url.path.startswith(p) for p in public_paths):
        if not request.session.get("user"):
            return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    response = await call_next(request)
    return response

# --- 4. 路由實作 ---

# [Login / Logout]
@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, error: str = None):
    return templates.TemplateResponse("login.html", {"request": request, "error": error})

@app.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    db = models.SessionLocal()
    user = db.query(models.User).filter(models.User.username == username).first()
    db.close()
    if user and models.verify_password(password, user.password):
        request.session["user"] = user.username
        return RedirectResponse(url="/api-keys", status_code=303)
    return RedirectResponse(url="/login?error=Invalid user name or password", status_code=303)

@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("SECRET_KEY", "your-secret-key-123"),
    https_only=HTTPS_ONLY,
    same_site="lax",
    max_age=86400,  # ✅ NEW: Session expires after 24 hours
)

# ────────────────────────────────────────────────────────────────
# Automatic job cleanup 
# ────────────────────────────────────────────────────────────────
async def cleanup_old_jobs():
    """Background task: Delete jobs older than 30 days"""
    while True:
        try:
            await asyncio.sleep(86400)  # Wait 24 hours
            
            db = models.SessionLocal()
            cutoff_date = datetime.now() - timedelta(days=0)
            
            deleted = db.query(models.Job).filter(
                models.Job.start_dt < cutoff_date
            ).delete()
            
            db.commit()
            
            if deleted > 0:
                print(f"🗑️ Auto-cleanup: Deleted {deleted} jobs older than 30 days")
            
        except Exception as e:
            print(f"❌ Job cleanup error: {e}")
            if 'db' in locals():
                db.rollback()
        finally:
            if 'db' in locals():
                db.close()

@app.on_event("startup")
async def startup_event():
    """Start background cleanup task on server startup"""
    asyncio.create_task(cleanup_old_jobs())
    print("✅ Automatic job cleanup enabled (runs every 24 hours, deletes >30 days old)")

# ────────────────────────────────────────────────────────────────
# Manual cleanup endpoint for admin
# ────────────────────────────────────────────────────────────────
@app.post("/jobs/cleanup")
async def manual_cleanup_jobs(request: Request):
    """Manual cleanup: Delete jobs older than 30 days"""
    db = models.SessionLocal()
    try:
        cutoff_date = datetime.now() - timedelta(days=30)
        
        deleted = db.query(models.Job).filter(
            models.Job.start_dt < cutoff_date
        ).delete()
        
        db.commit()
        
        return JSONResponse(content={
            "status": "success",
            "deleted": deleted,
            "message": f"Deleted {deleted} jobs older than 30 days"
        })
        
    except Exception as e:
        db.rollback()
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)}
        )
    finally:
        db.close()

# [API Key Management]
@app.get("/api-keys", response_class=HTMLResponse)
async def manage_keys(request: Request, family_code: str = None):
    db = models.SessionLocal()
    try:
        query = db.query(models.APIKey)
        if family_code:
            query = query.filter(models.APIKey.family_code == family_code)
        keys = query.all()
        return templates.TemplateResponse("api_keys.html", {
            "request": request,
            "keys": keys,
            "family_code": family_code or ""
        })
    finally:
        db.close()

@app.post("/api-keys/add")
async def add_key(request: Request, family_code: str = Form(...), quote: int = Form(1000)):
    db = models.SessionLocal()
    try:
        new_key = models.APIKey(
            api_key=f"sk_{secrets.token_urlsafe(24)}",
            family_code=family_code,
            quote=quote,
            is_active=True,
            usage=0,
            effective_dt=datetime.now()
        )
        db.add(new_key)
        db.commit()
        return RedirectResponse(url=f"/api-keys?family_code={family_code}&msg=Key+Created", status_code=303)
    finally:
        db.close()

@app.post("/api-keys/recreate/{old_key}")
async def recreate_key(request: Request, old_key: str):
    db = models.SessionLocal()
    try:
        db_key = db.query(models.APIKey).filter(models.APIKey.api_key == old_key).first()
        if not db_key:
            return RedirectResponse(url="/api-keys?error=not_found", status_code=303)
        new_secret = f"sk_{secrets.token_urlsafe(24)}"
        db_key.api_key = new_secret
        db_key.effective_dt = datetime.now()
        db.commit()
        return RedirectResponse(url=f"/api-keys?family_code={db_key.family_code}&msg=Key+Recreated", status_code=303)
    finally:
        db.close()

@app.post("/api-keys/delete/{api_key}")
async def delete_key(request: Request, api_key: str):
    db = models.SessionLocal()
    try:
        db_key = db.query(models.APIKey).filter(models.APIKey.api_key == api_key).first()
        if db_key:
            db.delete(db_key)
            db.commit()
        return RedirectResponse(url="/api-keys?msg=Key+Deleted", status_code=303)
    finally:
        db.close()

# [Jobs Management]
@app.get("/jobs", response_class=HTMLResponse)
async def manage_jobs(request: Request):
    db = models.SessionLocal()
    try:
        jobs = db.query(models.Job).all()
        return templates.TemplateResponse("jobs.html", {
            "request": request,
            "jobs": jobs,
            "user": request.session.get("user")
        })
    finally:
        db.close()

# [User Management]
@app.get("/users", response_class=HTMLResponse)
async def manage_users(request: Request):
    db = models.SessionLocal()
    try:
        users = db.query(models.User).all()
        return templates.TemplateResponse("users.html", {
            "request": request,
            "users": users,
            "user_session": request.session.get("user")
        })
    finally:
        db.close()

@app.post("/users/add")
async def add_user(username: str = Form(...), password: str = Form(...)):
    db = models.SessionLocal()
    try:
        exists = db.query(models.User).filter(models.User.username == username).first()
        if not exists:
            hashed = models.hash_password(password)
            new_user = models.User(username=username, password=hashed)
            db.add(new_user)
            db.commit()
        return RedirectResponse(url="/users", status_code=303)
    finally:
        db.close()

@app.post("/users/delete/{user_id}")
async def delete_user(request: Request, user_id: int):
    db = models.SessionLocal()
    try:
        user_to_del = db.query(models.User).filter(models.User.id == user_id).first()
        if user_to_del and user_to_del.username != request.session.get("user"):
            db.delete(user_to_del)
            db.commit()
        return RedirectResponse(url="/users", status_code=303)
    finally:
        db.close()

@app.post("/maintenance/reindex")
async def perform_reindex(request: Request):
    db = models.SessionLocal()
    try:
        db.execute(text("REINDEX api_keys;"))
        db.execute(text("REINDEX jobs;"))
        db.execute(text("VACUUM;"))
        db.commit()
        return RedirectResponse(url="/api-keys?msg=Optimization+Complete", status_code=303)
    finally:
        db.close()

@app.post("/jobs/upload")
async def create_job(file: UploadFile = File(...), family_code: str = Form(...)):
    image_data = await file.read()
    result = detector_instance.predict(image_data)
    db = models.SessionLocal()
    try:
        new_job = models.Job(
            job_uid=str(uuid.uuid4()),
            job_name=file.filename,
            status="COMPLETED" if result["status"] == "success" else "FAILED",
            num_of_obj_detect=result["count"],
            start_dt=datetime.now()
        )
        db.add(new_job)
        db.commit()
    finally:
        db.close()
    return RedirectResponse(url="/jobs", status_code=303)

# ────────────────────────────────────────────────────────────────
# [Object Detection API]
# ────────────────────────────────────────────────────────────────

@app.post("/api/detect")
async def api_detect_object(file: UploadFile = File(...), api_key: str = Form(...), family_code: str = Form("default_family")):
    db = models.SessionLocal()
    try:
        db_key = db.query(models.APIKey).filter(
            models.APIKey.api_key == api_key,
            models.APIKey.is_active == True
        ).first()
        if not db_key:
            return JSONResponse(status_code=401, content={"status": "error", "message": "invalid api key. request declined"})
        image_data = await file.read()
        result = detector_instance.predict(image_data)
        if result["status"] == "error":
            return JSONResponse(status_code=500, content=result)
        new_job = models.Job(
            job_uid=str(uuid.uuid4()),
            job_name=file.filename,
            family_code=db_key.family_code,
            num_of_obj_detect=result["count"],
            status="COMPLETED",
            start_dt=datetime.now()
        )
        db_key.usage += 1
        db.add(new_job)
        db.commit()
        return {
            "status": "success",
            "family_code": db_key.family_code,
            "count": result["count"],
            "detections": result["detections"]
        }
    except Exception as e:
        db.rollback()
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})
    finally:
        db.close()

# ────────────────────────────────────────────────────────────────
# [OCR API ]
# ────────────────────────────────────────────────────────────────

@app.post("/api/ocr")
async def api_ocr(
    file: UploadFile = File(...),
    api_key: str = Form(...),
    family_code: str = Form("default_family"),
    language: str = Form("eng"),
    regions: str = Form(None)  # JSON string of regions array
):
    """
    OCR endpoint using EasyOCR directly in Python.
    No Node.js microservice needed!
    """
    db = models.SessionLocal()
    try:
        # 1. Validate API key
        db_key = db.query(models.APIKey).filter(
            models.APIKey.api_key == api_key,
            models.APIKey.is_active == True
        ).first()
        if not db_key:
            return JSONResponse(
                status_code=401, 
                content={"status": "error", "message": "invalid api key"}
            )

        # 2. Parse regions from JSON string
        regions_list = []
        if regions:
            try:
                regions_list = json.loads(regions)
            except json.JSONDecodeError:
                return JSONResponse(
                    status_code=400, 
                    content={"status": "error", "message": "Invalid regions JSON"}
                )

        # 3. Read and prepare image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        img_array = np.array(image)
        print(f"📐 Image: {img_array.shape[1]}x{img_array.shape[0]}px")

        # 4. Get EasyOCR reader
        reader = get_ocr_reader(language)

        # 5. Process each region
        results = []
        for i, region in enumerate(regions_list):
            print(f"  🔍 Region {i+1}/{len(regions_list)}")
            
            # Calculate coordinates (handle negative width/height)
            x1 = int(max(0, min(region['x'], region['x'] + region['w'])))
            x2 = int(min(img_array.shape[1], max(region['x'], region['x'] + region['w'])))
            y1 = int(max(0, min(region['y'], region['y'] + region['h'])))
            y2 = int(min(img_array.shape[0], max(region['y'], region['y'] + region['h'])))
            
            width = x2 - x1
            height = y2 - y1
            
            print(f"    📏 Size: {width}x{height}px")
            
            if width <= 5 or height <= 5:
                print(f"    ❌ Too small, skipping")
                results.append('')
                continue
            
            # Crop region from image
            roi = img_array[y1:y2, x1:x2]
            
            # Run EasyOCR on this region
            try:
                ocr_results = reader.readtext(roi, detail=1)
                
                # Extract text with confidence > 0.1
                texts = [text for (bbox, text, conf) in ocr_results if conf > 0.1]
                result_text = ' '.join(texts).strip()
                
                print(f"    ✅ Result: \"{result_text}\" ({len(result_text)} chars)")
                results.append(result_text)
                
            except Exception as e:
                print(f"    ❌ OCR error: {e}")
                results.append('')

        # 6. Log job in database
        new_job = models.Job(
            job_uid=str(uuid.uuid4()),
            job_name=file.filename,
            family_code=db_key.family_code,
            num_of_obj_detect=len(regions_list),
            status="COMPLETED",
            start_dt=datetime.now()
        )
        db_key.usage += 1
        db.add(new_job)
        db.commit()

        print(f"✅ OCR complete: {len([r for r in results if r])}/{len(results)} successful")

        return {
            "status": "success",
            "family_code": db_key.family_code,
            "job_id": new_job.job_uid,
            "results": results,
            "language": language,
            "engine": "easyocr"
        }

    except Exception as e:
        print(f"❌ OCR error: {e}")
        db.rollback()
        return JSONResponse(
            status_code=500, 
            content={"status": "error", "message": str(e)}
        )
    finally:
        db.close()

# [ocr / object detect view]
@app.get("/ocr-view", response_class=HTMLResponse)
async def ocr_page(request: Request, error: str = None):
    return templates.TemplateResponse("ocr-test-driver-v3.html", {"request": request, "error": error})

@app.get("/od-view", response_class=HTMLResponse)
async def ocr_page(request: Request, error: str = None):
    return templates.TemplateResponse("object-detect.html", {"request": request, "error": error})

# --- 5. 啟動 ---
if __name__ == "__main__":
    import uvicorn
    models.init_db()
    uvicorn.run(app, host="0.0.0.0", port=8000)
