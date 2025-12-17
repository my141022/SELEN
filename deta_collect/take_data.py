import numpy as np
import cv2
import torch
from depth_anything_3.api import DepthAnything3

# 設定
DEVICE = "cuda"
RESIZE = (720, 1280)  # H, W -> Full HD
CHANNELS = 5  # RGB3 + Depth1 + Conf1
N_TASKS = 20
FRAMES_PER_TASK = 30*5

device = torch.device(DEVICE)
model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE").to(device)
model.eval()

# 保存用配列
task_array = np.zeros((N_TASKS, FRAMES_PER_TASK, CHANNELS, 280, 504), dtype=np.float32)
extrinsics_array = np.zeros((N_TASKS, FRAMES_PER_TASK, 3, 4), dtype=np.float32)
intrinsics_array = np.zeros((N_TASKS, FRAMES_PER_TASK, 3, 3), dtype=np.float32)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESIZE[1])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESIZE[0])

for n in range(N_TASKS):
    print(f"\n--- Task {n+1}/{N_TASKS} ---")
    print("Press SPACE to start recording this task...")
    
    # スペースキー待機
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.imshow("Waiting for SPACE", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # スペースキー
            break
        elif key == 27:  # ESCで終了
            cap.release()
            cv2.destroyAllWindows()
            exit()
    
    print("Recording started...")
    frames = []

    # フレーム収集
    for f in range(FRAMES_PER_TASK):
        ret, frame = cap.read()
        if not ret:
            continue
        frames.append(frame)
        cv2.imshow("Recording", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            cap.release()
            cv2.destroyAllWindows()
            exit()
    
    # Depth推論 & 保存
    for i, frame in enumerate(frames):
        frame_resized = cv2.resize(frame, (RESIZE[1], RESIZE[0]))
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

        with torch.no_grad():
            pred = model.inference([frame_rgb])
        print(pred)
        rgb = pred.processed_images[0].transpose(2,0,1).astype(np.float32)/255.0
        depth = pred.depth[0][np.newaxis,:,:]
        conf = pred.conf[0][np.newaxis,:,:]

        combined = np.concatenate([rgb, depth, conf], axis=0)
        task_array[n, i] = combined
        extrinsics_array[n, i] = pred.extrinsics[0]
        intrinsics_array[n, i] = pred.intrinsics[0]

print("All tasks recorded and processed.")

# 保存
np.savez_compressed("tasks_dataset.npz",
                    task_array=task_array,
                    extrinsics=extrinsics_array,
                    intrinsics=intrinsics_array)

cap.release()
cv2.destroyAllWindows()
print("Saved dataset: tasks_dataset.npz")
print("task_array shape:", task_array.shape)
