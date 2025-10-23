import cv2

# Load the Haar Cascade classifier for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
# - A "Haar Cascade" is a pre-trained AI model that knows what faces look like

# Initialize the webcam (camera 0 is usually your default webcam)
video_capture = cv2.VideoCapture(0)

# - cv2.VideoCapture(0) opens your webcam
# - The number 0 means "first camera" - if you have multiple cameras, try 1, 2, etc.

# Check if the webcam opened successfully
if not video_capture.isOpened():
    print("Error: Could not access the webcam")
    exit()

print("Face Detection Started! Press 'q' to quit.")


# Main loop - this runs continuously until we quit
while True:
    # Capture frame-by-frame from the webcam
    ret, frame = video_capture.read()
    # - video_capture.read() grabs one frame (image) from the webcam
    # - It returns TWO values:
    #   * ret (return): True if frame was captured successfully, False if failed
    #   * frame: The actual image data (a numpy array of pixels)

    # Check if frame was captured successfully
    if not ret:
        print("Error: Could not read frame")
        break
    # - Similar to the camera check earlier

    # Convert the frame to grayscale (Haar Cascade works better on grayscale images)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale frame
    faces = face_cascade.detectMultiScale(
        gray_frame, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(30, 30)
    )

    # - scaleFactor=1.1: How much to shrink the image at each scale
    #   The detector slides a "window" over the image at different sizes
    #   1.1 means shrink by 10% each time (checks faces at 100%, 90%, 80% size, etc.)

    # - minNeighbors=5: How many nearby detections needed to confirm a face
    #   The detector might find the same face multiple times at slightly different positions
    #   Higher value = fewer false positives but might miss real faces
    #   Lower value = more detections but more false alarms

    # - minSize=(30, 30): Minimum face size in pixels (width, height)
    #   Ignores anything smaller than 30x30 pixels
    #   Prevents detecting tiny false faces far away

    # RETURN VALUE:
    # - 'faces' is a list of rectangles, each representing one detected face
    # - Each rectangle is [x, y, width, height]
    #   * x, y: Top-left corner position
    #   * width, height: Size of the face box



    # Draw rectangles around the detected faces
    for (x, y, w, h) in faces: # - 'for' loops through each detected face
        # Draw a green rectangle around the face
        cv2.rectangle(
            frame,     # - frame: The original color image to draw on
            (x, y),    # - (x, y): Top-left corner coordinates of rectangle
            (x + w, y + h),  # - (x + w, y + h): Bottom-right corner coordinates
            (0, 255, 0),   # - (0, 255, 0): Rectangle color in BGR format
            5
        )

        # Add text label
        cv2.putText(
            frame,
            'Face',
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    # Display the number of faces detected
    face_count = len(faces) # - len(faces) counts how many faces were found
    cv2.putText(
        frame,
        f'Faces Detected: {face_count}',
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )
    # - f'Faces Detected: {face_count}' is an f-string (formatted string)

    # Display the resulting frame with detected faces
    cv2.imshow('Face Detection', frame) # - cv2.imshow() creates a window and displays the image

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up and release resources
video_capture.release()
# - Closes the connection to the webcam

cv2.destroyAllWindows()
# - Closes all OpenCV windows

print("Face Detection ended.")
