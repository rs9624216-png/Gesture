from flask import Flask, render_template, Response, redirect, url_for, request
import cv2
import math
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None

app = Flask(__name__)


# -------------------------------
# Variables for painting setup
# -------------------------------
brush_color = (255, 0, 255)  # Default pink color (BGR)
canvas = None
last_x, last_y = None, None

# Video capture from webcam
camera = cv2.VideoCapture(0)

USE_MEDIAPIPE = mp is not None
if USE_MEDIAPIPE:
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
else:
    hands = None
    print("⚠️ Mediapipe not found. Falling back to color-based tracking.")

# -------------------------------
# Helper: Generate paint frames
# -------------------------------
def generate_frames():
    global canvas, last_x, last_y, brush_color

    while True:
        success, frame = camera.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)  # Mirror view

        # Initialize canvas once
        if canvas is None or canvas.shape != frame.shape:
            canvas = np.zeros_like(frame)

        if USE_MEDIAPIPE:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                height, width, _ = frame.shape

                index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
                middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]

                index_x, index_y = int(index_tip.x * width), int(index_tip.y * height)
                middle_x, middle_y = int(middle_tip.x * width), int(middle_tip.y * height)

                index_finger_up = index_tip.y < index_pip.y
                finger_distance = math.hypot(index_x - middle_x, index_y - middle_y)

                if index_finger_up and finger_distance > 40:
                    if last_x is not None and last_y is not None:
                        cv2.line(canvas, (last_x, last_y), (index_x, index_y), brush_color, 8)
                    last_x, last_y = index_x, index_y
                else:
                    last_x, last_y = None, None

                cv2.circle(frame, (index_x, index_y), 10, (0, 255, 0), -1)
            else:
                last_x, last_y = None, None

        else:
            # Fallback: red marker tracking
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower_red1 = np.array([0, 120, 70])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 120, 70])
            upper_red2 = np.array([180, 255, 255])

            mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
            mask = mask1 | mask2
            mask = cv2.erode(mask, None, iterations=2)
            mask = cv2.dilate(mask, None, iterations=2)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                if area > 1500:
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    center_x = x + w // 2
                    center_y = y + h // 2

                    if last_x is not None and last_y is not None:
                        cv2.line(canvas, (last_x, last_y), (center_x, center_y), brush_color, 8)
                    last_x, last_y = center_x, center_y

                    cv2.circle(frame, (center_x, center_y), 10, (255, 255, 0), -1)
                else:
                    last_x, last_y = None, None
            else:
                last_x, last_y = None, None

        blended = cv2.addWeighted(frame, 0.6, canvas, 0.4, 0)
        cv2.rectangle(blended, (20, 20), (120, 70), brush_color, -1)
        cv2.putText(blended, "Brush", (25, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255 - brush_color[0], 255 - brush_color[1], 255 - brush_color[2]), 2, cv2.LINE_AA)

        ret, buffer = cv2.imencode('.jpg', blended)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# -------------------------------
# Routes
# -------------------------------
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/paint')
def paint():
    return render_template('paint.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/set_color', methods=['POST'])
def set_color():
    global brush_color, draw_color
    color = request.form.get('color')
    if color:
        color = color.lstrip('#')
        brush_color = tuple(int(color[i:i+2], 16) for i in (4, 2, 0))
        draw_color = brush_color
        print(f"🎨 Brush color set to: {brush_color}")
    return ("", 204)


@app.route('/clear_canvas', methods=['POST'])
def clear_canvas():
    global canvas
    if canvas is not None:
        canvas[:] = 0
    print("🧹 Canvas cleared")
    return redirect(url_for('paint'))

@app.route('/save_canvas', methods=['POST'])
def save_canvas():
    global canvas
    if canvas is not None:
        cv2.imwrite('saved_drawing.png', canvas)
        print("💾 Drawing saved as saved_drawing.png")
    return redirect(url_for('paint'))

# -------------------------------
# Live caricature section
# -------------------------------
@app.route('/capture_cartoon', methods=['GET', 'POST'])
def capture_cartoon():
    return render_template('capture_cartoon.html')

@app.route('/live_video_feed')
def live_video_feed():
    """Normal live webcam feed (left container)"""
    def stream():
        while True:
            success, frame = camera.read()
            if not success:
                break
            frame = cv2.flip(frame, 1)
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    return Response(stream(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/cartoon_video_feed')
def cartoon_video_feed():
    """Funny live caricature feed (right container)"""
    def cartoonize_stream():
        while True:
            success, frame = camera.read()
            if not success:
                break
            frame = cv2.flip(frame, 1)

            # Cartoon effect
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.medianBlur(gray, 7)
            edges = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9
            )
            color = cv2.bilateralFilter(frame, 15, 300, 300)
            cartoon = cv2.bitwise_and(color, color, mask=edges)

            # Add a light wavy distortion (funny look)
            rows, cols, _ = cartoon.shape
            for i in range(0, rows, 20):
                offset = int(5 * np.sin(i / 10.0))
                cartoon[i:rows, :] = np.roll(cartoon[i:rows, :], offset, axis=1)

            ret, buffer = cv2.imencode('.jpg', cartoon)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    return Response(cartoonize_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/capture_image', methods=['POST'])
def capture_image():
    success, frame = camera.read()
    if not success:
        return redirect(url_for('capture_cartoon'))

    frame = cv2.flip(frame, 1)

    # Apply a light caricature (funny) effect
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9
    )
    color = cv2.bilateralFilter(frame, 9, 250, 250)
    caricature = cv2.bitwise_and(color, color, mask=edges)

    output_path = 'static/captured_image.jpg'
    cv2.imwrite(output_path, caricature)

    print("✅ Image captured and saved as static/captured_image.jpg")

    return render_template('capture_cartoon.html', captured_path='captured_image.jpg')

@app.route('/click_image', methods=['POST'])
def click_image():
    success, frame = camera.read()
    if not success:
        return redirect(url_for('capture_cartoon'))

    frame = cv2.flip(frame, 1)

    # Convert image to a funny caricature effect
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9
    )
    color = cv2.bilateralFilter(frame, 9, 250, 250)
    caricature = cv2.bitwise_and(color, color, mask=edges)

    # Slight distortion for fun look
    rows, cols, _ = caricature.shape
    center_x, center_y = cols // 2, rows // 2
    matrix = cv2.getRotationMatrix2D((center_x, center_y), 0, 1.15)
    caricature = cv2.warpAffine(caricature, matrix, (cols, rows))

    # Save preview
    output_path = 'static/caricature_preview.jpg'
    cv2.imwrite(output_path, caricature)

    print("✅ Caricature preview saved at:", output_path)
    return render_template('capture_cartoon.html', caricature_path='caricature_preview.jpg')


@app.route('/save_caricature', methods=['POST'])
def save_caricature():
    src_path = 'static/caricature_preview.jpg'
    final_path = 'static/caricature_saved.jpg'
    img = cv2.imread(src_path)
    if img is not None:
        cv2.imwrite(final_path, img)
        print("💾 Caricature saved as:", final_path)
    return render_template('capture_cartoon.html', caricature_path='caricature_saved.jpg')

# -------------------------------
# Run App
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5070)