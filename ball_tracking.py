from ultralytics import YOLO

model = YOLO("best.pt")

model.predict(
    source="ping_pong.mp4",
    show=True,     # 👈 shows video window
    save=False,    # 👈 prevents saving to runs/
    conf=0.25
)