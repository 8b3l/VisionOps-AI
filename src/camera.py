import cv2
import time




cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera")
    cap.release()
    exit()


start_time = time.perf_counter()
frame_count = 0
fps = 0.0
while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame")
        break

    processing_start = time.perf_counter()
    

    height, width = frame.shape[:2]        

    frame_count += 1

    current_time = time.perf_counter()
    elapsed_time = current_time - start_time

    if elapsed_time >= 1.0:
        fps = frame_count / elapsed_time

        frame_count = 0
        start_time = current_time

    cv2.putText(
        frame,
        f"Resolution: {width}x{height}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )
    channels = frame.shape[2]
    cv2.putText(
        frame,
        f"Channels: {channels}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
   )

    cv2.putText(
        frame,
        f"[FPS]: {fps:.2f}",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
       )


    processing_end = time.perf_counter()

    latency = (processing_end - processing_start) * 1000

    cv2.putText(
        frame,
        f"Latency: {latency:.2f} ms",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
       )

    
    
    
    
    cv2.imshow("VisionOps AI", frame)

    key = cv2.waitKey(1) & 0xFF

    if key in (ord("q"), ord("Q"), 27):
        break



cap.release()
cv2.destroyAllWindows()



