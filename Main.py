# ============================================
# 🚌 BUS PASSENGER DETECTION WITH YOLOv8s
# ============================================
from flask import Flask, render_template, request, redirect, session, flash, url_for
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from ultralytics import YOLO

import os
import cv2
import numpy as np
from datetime import datetime
import json
import time

# ============================================
# 📱 FLASK CONFIG
# ============================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'bus-yolo8s-system-2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///bus_system.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# ============================================
# 🤖 LOAD YOLOv8s ONCE (IMPORTANT)
# ============================================
print("📦 Loading YOLOv8s model...")
yolo_model = YOLO("yolov8s.pt")
print("✅ YOLOv8s ready")

# ============================================
# 📊 DATABASE MODELS
# ============================================
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    name = db.Column(db.String(100))

class DetectionResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(200), nullable=False)
    filepath = db.Column(db.String(500), nullable=False)
    person_count = db.Column(db.Integer, default=0)
    detected_objects = db.Column(db.Text)
    upload_time = db.Column(db.DateTime, default=datetime.utcnow)
    uploaded_by = db.Column(db.Integer, db.ForeignKey('user.id'))
    detection_method = db.Column(db.String(50), default='YOLOv8s')
    confidence_avg = db.Column(db.Float, default=0.0)

# ============================================
# 🔧 HELPERS
# ============================================
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============================================
# 🤖 YOLOv8s DETECTION (PERSON ONLY)
# ============================================
def detect_with_yolov8s(image_path):
    """
    Robust YOLOv8s detection function that handles multiple ultralytics return formats.
    Returns: person_count, detected_objects(list), detected_filename, avg_conf, method_name
    """
    print(f"\n🚀 YOLOv8s detecting: {image_path}")
    start = time.time()

    # load image for drawing
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Unable to read image:", image_path)
        return 0, [], None, 0.0, "IMAGE ERROR"
    original = img.copy()

    # Run model.predict (stable API)
    try:
        results = yolo_model.predict(
            source=image_path,
            conf=0.25,
            iou=0.45,
            verbose=False
        )
    except Exception as e:
        print("❌ YOLO predict() failed:", repr(e))
        return 0, [], None, 0.0, f"YOLO ERROR: {e}"

    # Normalize results -> get first result 'r'
    try:
        r = results[0] if isinstance(results, (list, tuple)) and len(results) > 0 else results
    except Exception:
        r = results

    # Prepare containers
    person_count = 0
    detected_objects = []
    confidences = []

    # Try multiple ways to extract boxes, confs and classes
    xyxy = np.zeros((0,4), dtype=int)
    confs = np.array([], dtype=float)
    clss = np.array([], dtype=int)

    # 1) If r has attribute 'boxes' (typical Results)
    try:
        if hasattr(r, "boxes") and r.boxes is not None:
            boxes_obj = r.boxes
            # boxes_obj may provide attributes .xyxy, .conf, .cls
            try:
                # prefer converting via .xyxy/.conf/.cls if present
                xyxy_arr = getattr(boxes_obj, "xyxy", None)
                conf_arr = getattr(boxes_obj, "conf", None)
                cls_arr = getattr(boxes_obj, "cls", None)

                # convert tensors to numpy if necessary
                def to_numpy(x):
                    try:
                        import torch
                        if hasattr(x, "cpu") and hasattr(x, "numpy"):
                            return x.cpu().numpy()
                    except Exception:
                        pass
                    try:
                        return np.array(x)
                    except Exception:
                        return None

                if xyxy_arr is not None:
                    xyxy = to_numpy(xyxy_arr)
                if conf_arr is not None:
                    confs = to_numpy(conf_arr)
                if cls_arr is not None:
                    clss = to_numpy(cls_arr).astype(int)

                # If any are None, fallback handled below
                if xyxy is None: xyxy = np.zeros((0,4), dtype=int)
                if confs is None: confs = np.array([], dtype=float)
                if clss is None: clss = np.array([], dtype=int)

            except Exception as ex:
                print("⚠️ parsing boxes_obj failed:", ex)
    except Exception as ex:
        print("⚠️ r.boxes access failed:", ex)

    # 2) If previous extraction didn't produce usable arrays, try direct numpy conversion
    try:
        if (xyxy.size == 0 and hasattr(r, "boxes")):
            try:
                arr = np.array(r.boxes)
                if arr.ndim == 2 and arr.shape[1] >= 6:
                    xyxy = arr[:, :4].astype(int)
                    confs = arr[:, 4].astype(float)
                    clss = arr[:, 5].astype(int)
            except Exception:
                pass
    except Exception:
        pass

    # 3) If r itself is a tensor/array of detections (some ultralytics versions)
    try:
        if (xyxy.size == 0):
            try:
                import torch
                if isinstance(r, torch.Tensor):
                    arr = r.cpu().numpy()
                else:
                    arr = np.array(r)
                if arr.ndim == 2 and arr.shape[1] >= 6:
                    xyxy = arr[:, :4].astype(int)
                    confs = arr[:, 4].astype(float)
                    clss = arr[:, 5].astype(int)
            except Exception:
                pass
    except Exception:
        pass

    # Final safety: ensure 1D arrays
    try:
        confs = np.asarray(confs).reshape(-1)
        clss = np.asarray(clss).reshape(-1).astype(int)
        if xyxy.ndim == 1:
            xyxy = xyxy.reshape(-1, 4)
    except Exception:
        xyxy = np.zeros((0,4), dtype=int)
        confs = np.array([], dtype=float)
        clss = np.array([], dtype=int)

    # Now iterate detections and filter person class (COCO id 0)
    num_dets = len(confs)
    for i in range(num_dets):
        try:
            cls_id = int(clss[i])
            conf = float(confs[i])
            if cls_id != 0:
                continue
            x1, y1, x2, y2 = map(int, xyxy[i])
        except Exception:
            continue

        person_count += 1
        cv2.rectangle(original, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(original, f"Person {person_count} {conf:.0%}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        detected_objects.append({
            "name": "person",
            "confidence": conf,
            "box": [int(x1), int(y1), int(x2), int(y2)]
        })
        confidences.append(conf)

    # Save annotated image
    detected_filename = f"detected_{os.path.basename(image_path)}"
    detected_path = os.path.join(app.config['UPLOAD_FOLDER'], detected_filename)
    try:
        cv2.imwrite(detected_path, original)
    except Exception as e:
        print("⚠️ Failed to write detected image:", e)

    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    elapsed = time.time() - start
    print(f"✅ YOLOv8s: {person_count} persons | {elapsed:.2f}s")

    return person_count, detected_objects, detected_filename, avg_conf, "YOLOv8s"

# ============================================
# 🌐 ROUTES
# ============================================

@app.route('/')
def landing():
    return render_template('landing.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        user = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['user_name'] = user.name
            return redirect('/dashboard')
        else:
            return render_template('login.html', error='Email atau password salah')

    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']

        if User.query.filter_by(email=email).first():
            flash("Email sudah terdaftar")
            return redirect('/register')

        new_user = User(
            name=name,
            email=email,
            password=generate_password_hash(password)
        )
        db.session.add(new_user)
        db.session.commit()

        flash("Registrasi berhasil, silakan login")
        return redirect('/login')

    return render_template('register.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect('/login')

    today = datetime.utcnow().date()
    today_results = DetectionResult.query.filter(
        db.func.date(DetectionResult.upload_time) == today
    ).all()

    total_persons = sum(r.person_count for r in today_results)
    total_uploads = len(today_results)

    return render_template(
        'dashboard.html',
        user_name=session['user_name'],
        total_persons_today=total_persons,
        total_uploads_today=total_uploads
    )

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'user_id' not in session:
        return redirect('/login')

    if request.method == 'GET':
        return render_template('upload.html')

    # ===== POST =====
    if 'photo' not in request.files:
        flash("File tidak ditemukan")
        return redirect(request.url)

    file = request.files['photo']
    if file.filename == '':
        flash("File kosong")
        return redirect(request.url)

    if not allowed_file(file.filename):
        flash("Format file tidak didukung")
        return redirect(request.url)

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # 🔥 YOLO DETECTION
    person_count, detected_objects, detected_filename, avg_conf, method = detect_with_yolov8s(filepath)

    # 🔥 SIMPAN KE DATABASE (INI YANG HILANG!)
    result = DetectionResult(
        filename=filename,
        filepath=filepath,
        person_count=person_count,
        detected_objects=json.dumps(detected_objects),
        uploaded_by=session['user_id'],
        detection_method=method,
        confidence_avg=avg_conf
    )
    db.session.add(result)
    db.session.commit()

    # 🔥 LANGSUNG KE HASIL
    return redirect(url_for('results', result_id=result.id))


@app.route('/results/<int:result_id>')
def results(result_id):
    if 'user_id' not in session:
        return redirect('/login')

    result = DetectionResult.query.get_or_404(result_id)
    detected_image = f"uploads/detected_{result.filename}"

    detected_objects = json.loads(result.detected_objects) if result.detected_objects else []

    return render_template(
        'results.html',
        result=result,
        detected_objects=detected_objects,
        detected_image=detected_image,
        user_name=session['user_name']
    )

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')

# ============================================
# 🚀 INIT
# ============================================
def init_db():
    with app.app_context():
        db.create_all()

        admin = User.query.filter_by(email="admin@bus.com").first()
        if not admin:
            admin = User(
                email="admin@bus.com",
                password=generate_password_hash("admin123"),
                name="Admin"
            )
            db.session.add(admin)
        else:
            admin.password = generate_password_hash("admin123")

        db.session.commit()

if __name__ == "__main__":
    init_db()
    print("🌐 http://localhost:5000")
    print("👤 admin@bus.com / admin123")
    app.run(debug=True, use_reloader=False)
