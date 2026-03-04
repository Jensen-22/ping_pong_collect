from ultralytics import YOLO

model = YOLO("best.pt")

model.predict(
    source="metal_ball.webp",
    show=True,     # 👈 display result
    save=True,    # 👈 do NOT save to runs/
    conf=0.25
)