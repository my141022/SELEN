import numpy as np
import cv2
import os
import datetime

# ==========================================
# 1. 撮影設定 (スクリプト上で指定)
# ==========================================
TASK_NAME = "pick_circle"  # 保存ファイル名に使用
N_EPISODES = 3            # 撮影回数
FRAMES_PER_TASK = 30      # 1回の撮影フレーム数 (30fpsで3秒分)

# 保存ディレクトリ
BASE_DIR = "../data/raw"
os.makedirs(BASE_DIR, exist_ok=True)

# 解像度
RESIZE = (720, 1280)

# ==========================================
# 2. 準備
# ==========================================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESIZE[1])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESIZE[0])

print(f"\n[SELEN] Start: {TASK_NAME} ({N_EPISODES} episodes)")
print("Window commands: [SPACE] to REC, [y] to SAVE, [n] to RETRY")

all_episodes = []

# ==========================================
# 3. メインループ
# ==========================================
try:
    while len(all_episodes) < N_EPISODES:
        current_ep = len(all_episodes) + 1
        recorded_frames = []

        # --- Phase 1: 開始待機 (SPACE) ---
        while True:
            ret, frame = cap.read()
            if not ret: continue
            
            # 表示用コピーを作成 (ここにだけUIを描画)
            display = frame.copy()
            cv2.rectangle(display, (40, 20), (600, 130), (0, 0, 0), -1)
            cv2.putText(display, f"READY: Ep {current_ep}/{N_EPISODES}", (50, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, "Press SPACE to START", (50, 105), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            cv2.imshow("SELEN Recorder", display)
            if cv2.waitKey(1) & 0xFF == 32: # SPACE
                break

        # --- Phase 2: 録画 ---
        for f_idx in range(FRAMES_PER_TASK):
            ret, frame = cap.read()
            if not ret: break
            
            # 【重要】マークのない生の frame を保存用に追加
            recorded_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # 表示用コピーにのみ録画マークを描画
            display = frame.copy()
            cv2.circle(display, (40, 40), 15, (0, 0, 255), -1)
            cv2.putText(display, f"REC: {f_idx+1}/{FRAMES_PER_TASK}", (70, 55), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("SELEN Recorder", display)
            cv2.waitKey(1)

        # --- Phase 3: 判定 (y/n) ---
        while True:
            ret, frame = cap.read()
            display = frame.copy()
            cv2.rectangle(display, (40, 20), (600, 130), (0, 0, 0), -1)
            cv2.putText(display, "DONE! KEEP IT?", (50, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(display, "[y]: Save / [n]: Retry", (50, 105), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            cv2.imshow("SELEN Recorder", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('y'):
                all_episodes.append(np.array(recorded_frames, dtype=np.uint8))
                print(f"-> Ep {current_ep} Saved.")
                break
            elif key == ord('n'):
                print(f"-> Ep {current_ep} Discarded.")
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

# ==========================================
# 4. 集約保存
# ==========================================
if all_episodes:
    final_data = np.stack(all_episodes, axis=0)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(BASE_DIR, f"{TASK_NAME}.npz")

    np.savez_compressed(
        save_path,
        video=final_data,
        task_name=TASK_NAME,
        timestamp=timestamp,
        resolution=np.array(RESIZE)
    )
    print(f"\nSaved {len(all_episodes)} clean episodes to {save_path}")