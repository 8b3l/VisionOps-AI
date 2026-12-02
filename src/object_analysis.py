
import cv2


def analyze_objects(mask, min_area=500):

    if min_area < 0:
        raise ValueError("Minimum area cannot be negative")

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    objects = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        perimeter = cv2.arcLength(contour, True)

        x, y, w, h = cv2.boundingRect(contour)

        moments = cv2.moments(contour)

        centroid = None

        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

            centroid = (cx, cy)

        objects.append({
            "contour": contour,
            "area": area,
            "perimeter": perimeter,
            "bbox": (x, y, w, h),
            "centroid": centroid
        })

    return objects


def draw_objects(frame, objects):

    output = frame.copy()

    for obj in objects:

        x, y, w, h = obj["bbox"]

        cv2.drawContours(
            output,
            [obj["contour"]],
            -1,
            (0, 255, 255),
            2
        )

        cv2.rectangle(
            output,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 255, 0),
            2
        )

        if obj["centroid"] is not None:
            cv2.circle(
                output,
                obj["centroid"],
                4,
                (0, 0, 255),
                -1
            )

        cv2.putText(
            output,
            f"Area: {obj['area']:.0f}",
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    return output
