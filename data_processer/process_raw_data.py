import os
# WSL2等でのレンダリングエラー対策
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import numpy as np
import cv2
import torch
import gc
import time
from pathlib import Path
import glob

# --- モデル関連のインポート ---
from depth_anything_3.api import DepthAnything3
from hamer.models import load_hamer, DEFAULT_CHECKPOINT
from hamer.utils import recursive_to
from hamer.datasets.vitdet_dataset import ViTDetDataset
from vitpose_model import ViTPoseModel
from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
from detectron2.config import LazyConfig
import hamer

# ==========================================
# 0. 設定 (Configuration)
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# パス設定
INPUT_DIR = "/mnt/e/Document/SELEN/data/raw/pick_up_the_cylinder_20260107_204658"
OUTPUT_DIR = "/mnt/e/Document/SELEN/data/processed/pick_up_the_cylinder_test_time"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_FILES = [os.path.basename(f) for f in glob.glob(os.path.join(INPUT_DIR, "*.npz"))]
TARGET_FILES.sort()

# パラメータ
OUT_H, OUT_W = 280, 504 
FINGER_WIDTH_M = 0.015 
FRAME_STEP = 1         
SMOOTHING_ALPHA = 0.75
MAX_HAND_DEPTH = 5.0    
TRACKING_DIST_THR = 0.8 

# ==========================================
# ユーティリティ
# ==========================================
def clean_gpu():
    torch.cuda.empty_cache()
    gc.collect()

def calculate_iou(box1, box2):
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0
    box1Area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2Area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    iou = interArea / float(box1Area + box2Area - interArea)
    return iou

# ==========================================
# メイン処理ループ
# ==========================================
print(f"Found {len(TARGET_FILES)} files to process.")

for file_idx, filename in enumerate(TARGET_FILES):
    input_path = os.path.join(INPUT_DIR, filename)
    save_path = os.path.join(OUTPUT_DIR, filename)

    if os.path.exists(save_path):
        print(f"[{file_idx+1}/{len(TARGET_FILES)}] Skipping {filename}: Already processed.")
        continue

    print(f"\n==========================================")
    print(f"[{file_idx+1}/{len(TARGET_FILES)}] Processing File: {filename}")
    print(f"==========================================")

    # ★ ファイル全体の計測開始
    file_start_time = time.time()

    # 1. データロード
    # ----------------------------------------------------------------------
    print(">>> [Phase 0] Loading Data...")
    t_start_load = time.time()
    
    try:
        data_load = np.load(input_path)
        if 'video' not in data_load:
            print(f"Error: 'video' key not found.")
            continue
        raw_video = data_load['video']
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        continue

    if raw_video.ndim == 4: raw_video = raw_video[np.newaxis, ...]
    raw_video = raw_video[:, ::FRAME_STEP]
    
    n_tasks, n_frames = raw_video.shape[0], raw_video.shape[1]
    
    all_frames_rgb = []
    all_frames_bgr = []
    for t in range(n_tasks):
        t_rgb, t_bgr = [], []
        for f in range(n_frames):
            frame_raw = raw_video[t, f]
            rgb = cv2.resize(frame_raw, (OUT_W, OUT_H))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            t_rgb.append(rgb)
            t_bgr.append(bgr)
        all_frames_rgb.append(t_rgb)
        all_frames_bgr.append(t_bgr)

    res_depth = [[None]*n_frames for _ in range(n_tasks)]
    res_detect = [[None]*n_frames for _ in range(n_tasks)]

    # 結果保存用配列
    new_landmarks_3d = np.zeros((n_tasks, n_frames, 2, 21, 3), dtype=np.float32)
    new_landmarks_2d = np.zeros((n_tasks, n_frames, 2, 21, 2), dtype=np.float32)
    new_wrist_pos = np.zeros((n_tasks, n_frames, 2, 3), dtype=np.float32)
    new_finger_rot = np.zeros((n_tasks, n_frames, 2, 15, 3, 3), dtype=np.float32)
    for idx in range(15):
        new_finger_rot[:, :, :, idx, :, :] = np.eye(3, dtype=np.float32)
    new_wrist_orient = np.zeros((n_tasks, n_frames, 2, 3, 3), dtype=np.float32)
    for i in range(2):
        new_wrist_orient[:, :, i, :, :] = np.eye(3, dtype=np.float32)

    new_task_array = np.zeros((n_tasks, n_frames, 5, OUT_H, OUT_W), dtype=np.float32)
    new_intrinsics = np.zeros((n_tasks, n_frames, 3, 3), dtype=np.float32)
    new_extrinsics = np.zeros((n_tasks, n_frames, 4, 4), dtype=np.float32)
    new_extrinsics[:] = np.eye(4, dtype=np.float32)
    
    t_end_load = time.time()
    print(f" -> Load Time: {t_end_load - t_start_load:.2f} sec")

    # ----------------------------------------------------------------------
    # STAGE 1: Depth Estimation
    # ----------------------------------------------------------------------
    print("\n>>> [Stage 1] Depth Estimation...")
    t_start_s1 = time.time()
    clean_gpu()
    
    device = torch.device(DEVICE)
    da3_base = DepthAnything3.from_pretrained("depth-anything/da3-base").to(device).eval()
    da3_metric = DepthAnything3.from_pretrained("depth-anything/da3metric-large").to(device).eval()
    
    with torch.no_grad():
        for t in range(n_tasks):
            bs = 32
            for i in range(0, n_frames, bs):
                batch_rgb = all_frames_rgb[t][i : i+bs]
                if not batch_rgb: continue
                
                preds_base = da3_base.inference(batch_rgb)
                preds_metric = da3_metric.inference(batch_rgb)
                
                for j, _ in enumerate(batch_rgb):
                    f_idx = i + j
                    depth_m = preds_metric.depth[j]
                    conf = preds_metric.conf[j] if preds_metric.conf is not None else np.ones((OUT_H, OUT_W), dtype=np.float32)
                    conf = cv2.resize(conf, (OUT_W, OUT_H))
                    
                    K = preds_base.intrinsics[j] if preds_base.intrinsics is not None else np.eye(3)
                    ext = preds_base.extrinsics[j] if preds_base.extrinsics is not None else np.eye(4)
                    if ext.shape == (3, 4):
                        ext_4x4 = np.eye(4, dtype=np.float32)
                        ext_4x4[:3, :4] = ext
                        ext = ext_4x4
                    
                    res_depth[t][f_idx] = {'depth': depth_m, 'K': K}
                    
                    rgb_norm = batch_rgb[j].transpose(2, 0, 1).astype(np.float32) / 255.0
                    new_task_array[t, f_idx] = np.concatenate([rgb_norm, depth_m[np.newaxis], conf[np.newaxis]], axis=0)
                    new_intrinsics[t, f_idx] = K
                    new_extrinsics[t, f_idx] = ext
                
                print(f"\r   Task {t}: Depth {min(i+bs, n_frames)}/{n_frames}", end="")
    
    del da3_base, da3_metric
    clean_gpu()
    t_end_s1 = time.time()
    print(f"\n -> Stage 1 Time: {t_end_s1 - t_start_s1:.2f} sec")

    # ----------------------------------------------------------------------
    # STAGE 2: Hand Detection
    # ----------------------------------------------------------------------
    print("\n>>> [Stage 2] Hand Detection (ViTDet-H)...")
    t_start_s2 = time.time()
    
    det_cfg_path = Path(hamer.__file__).parent / 'configs' / 'cascade_mask_rcnn_vitdet_h_75ep.py'
    det_cfg = LazyConfig.load(str(det_cfg_path))
    det_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
    det_cfg.train.device = "cuda"
    detector = DefaultPredictor_Lazy(det_cfg)
    
    for t in range(n_tasks):
        for f_idx in range(n_frames):
            frame_bgr = all_frames_bgr[t][f_idx]
            det_out = detector(frame_bgr)
            instances = det_out['instances'].to("cpu")
            valid_idx = (instances.pred_classes == 0) & (instances.scores > 0.15)
            
            if valid_idx.any():
                res_detect[t][f_idx] = {
                    'boxes': instances.pred_boxes.tensor[valid_idx].numpy(),
                    'masks': instances.pred_masks[valid_idx].numpy(),
                    'scores': instances.scores[valid_idx].numpy()
                }
            if f_idx % 5 == 0:
                print(f"\r   Task {t}: Detection {f_idx+1}/{n_frames}", end="")

    del detector
    clean_gpu()
    t_end_s2 = time.time()
    print(f"\n -> Stage 2 Time: {t_end_s2 - t_start_s2:.2f} sec")

    # ----------------------------------------------------------------------
    # STAGE 3: ViTPose & HaMeR
    # ----------------------------------------------------------------------
    print("\n>>> [Stage 3] ViTPose & HaMeR Inference...")
    t_start_s3 = time.time()
    
    cpm = ViTPoseModel(device)
    hamer_model, hamer_cfg = load_hamer(DEFAULT_CHECKPOINT)
    hamer_model = hamer_model.to(device).eval()
    
    for t in range(n_tasks):
        last_landmarks_3d = {0: None, 1: None}
        
        for f_idx in range(n_frames):
            print(f"\r   Task {t}: Processing {f_idx+1}/{n_frames}", end="")
            
            depth_data = res_depth[t][f_idx]
            det_data = res_detect[t][f_idx]
            if det_data is None or depth_data is None: continue
            
            full_depth_m = depth_data['depth']
            K = depth_data['K']
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            
            pred_bboxes = det_data['boxes']
            pred_masks = det_data['masks']
            pred_scores = det_data['scores']
            
            real_hand_indices = []
            for m_i, mask in enumerate(pred_masks):
                median_depth = np.median(full_depth_m[mask])
                if 0.1 < median_depth < MAX_HAND_DEPTH:
                    real_hand_indices.append(m_i)
            
            if not real_hand_indices: continue
            
            frame_rgb = all_frames_rgb[t][f_idx]
            vit_in_bboxes = [np.concatenate([pred_bboxes[ri:ri+1], pred_scores[ri:ri+1, None]], axis=1) for ri in real_hand_indices]
            vit_out = cpm.predict_pose(frame_rgb, vit_in_bboxes)
            
            bboxes_list, sides_list, masks_list, scores_list = [], [], [], []
            
            for v_i, p in enumerate(vit_out):
                orig_idx = real_hand_indices[v_i]
                hand_candidates = []
                for detected_side, keyp in [(0, p['keypoints'][-42:-21]), (1, p['keypoints'][-21:])]:
                    valid_mask = keyp[:, 2] > 0.2
                    if np.sum(valid_mask) > 3: 
                        bbox = [keyp[:,0].min(), keyp[:,1].min(), keyp[:,0].max(), keyp[:,1].max()]
                        conf_score = np.sum(keyp[:, 2][valid_mask])
                        hand_candidates.append({
                            'side': detected_side,
                            'bbox': bbox,
                            'score': conf_score,
                            'mask_idx': orig_idx
                        })

                final_hands = []
                if len(hand_candidates) == 2:
                    h1, h2 = hand_candidates[0], hand_candidates[1]
                    iou = calculate_iou(h1['bbox'], h2['bbox'])
                    if iou > 0.6:
                        winner = h1 if h1['score'] > h2['score'] else h2
                        final_hands.append(winner)
                    else:
                        final_hands.append(h1)
                        final_hands.append(h2)
                elif len(hand_candidates) == 1:
                    final_hands.append(hand_candidates[0])

                for h in final_hands:
                    bboxes_list.append(h['bbox'])
                    sides_list.append(h['side'])
                    masks_list.append(pred_masks[h['mask_idx']])
                    scores_list.append(pred_scores[h['mask_idx']])

            if not bboxes_list: continue
            
            # --- HaMeR 推論 ---
            dataset = ViTDetDataset(hamer_cfg, all_frames_bgr[t][f_idx], np.array(bboxes_list), np.array(sides_list), rescale_factor=2.0)
            loader = torch.utils.data.DataLoader(dataset, batch_size=len(bboxes_list), shuffle=False)
            
            frame_candidates = []
            
            for batch in loader:
                batch = recursive_to(batch, device)
                with torch.no_grad():
                    out, pred_param = hamer_model(batch)
                
                joints_3d_rel_raw = out['pred_keypoints_3d'].cpu().numpy()
                joints_2d_norm = out['pred_keypoints_2d'].cpu().numpy()
                
                pred_orient_batch = pred_param['global_orient'].detach().cpu().numpy()
                pred_hand_pose_batch = pred_param['hand_pose'].detach().cpu().numpy()

                for h_idx in range(len(bboxes_list)):
                    side = sides_list[h_idx]
                    box_c, box_s = batch["box_center"][h_idx].cpu().numpy(), batch["box_size"][h_idx].cpu().numpy()
                    hand_mask = masks_list[h_idx]
                    current_det_score = scores_list[h_idx]
                    
                    current_orient = pred_orient_batch[h_idx, 0] # (3, 3) Matrix

                    u_px = joints_2d_norm[h_idx, :, 0] * box_s + box_c[0]
                    v_px = joints_2d_norm[h_idx, :, 1] * box_s + box_c[1]

                    rel_j3d = joints_3d_rel_raw[h_idx].copy()
                    rel_j3d -= rel_j3d[0] 

                    # 1. Depthからのターゲット点群生成
                    valid_tgt_indices = []
                    for k in range(21):
                        ui, vi = int(np.clip(u_px[k], 0, OUT_W-1)), int(np.clip(v_px[k], 0, OUT_H-1))
                        if hand_mask[vi, ui] == 0 or full_depth_m[vi, ui] <= 0: continue
                        dynamic_threshold = (FINGER_WIDTH_M * fx) / full_depth_m[vi, ui]
                        
                        is_occluded = False
                        for other_idx in valid_tgt_indices:
                            dist_2d = np.linalg.norm([u_px[k] - u_px[other_idx], v_px[k] - v_px[other_idx]])
                            if dist_2d < dynamic_threshold:
                                if rel_j3d[k, 2] > rel_j3d[other_idx, 2]: is_occluded = True; break
                                elif rel_j3d[other_idx, 2] > rel_j3d[k, 2]: valid_tgt_indices.remove(other_idx); break
                        if not is_occluded: valid_tgt_indices.append(k)

                    full_tgt_pts = {}
                    for k in valid_tgt_indices:
                        safe_u = int(np.clip(u_px[k], 0, OUT_W - 1))
                        safe_v = int(np.clip(v_px[k], 0, OUT_H - 1))
                        z_val = full_depth_m[safe_v, safe_u]
                        pt = np.array([
                            (u_px[k] - cx) * z_val / fx,
                            (v_px[k] - cy) * z_val / fy,
                            z_val
                        ])
                        full_tgt_pts[k] = pt

                    s_opt = 1.0

                    safe_u0 = int(np.clip(u_px[0], 0, OUT_W - 1))
                    safe_v0 = int(np.clip(v_px[0], 0, OUT_H - 1))
                    val_at_wrist = full_depth_m[safe_v0, safe_u0]
                    if val_at_wrist > 0: z_wrist = val_at_wrist
                    elif np.any(hand_mask > 0): z_wrist = np.median(full_depth_m[hand_mask > 0])
                    else: z_wrist = 0.5

                    final_j3d = rel_j3d * s_opt + np.array([
                        (u_px[0] - cx) * z_wrist / fx, 
                        (v_px[0] - cy) * z_wrist / fy, 
                        z_wrist
                    ])
                    final_orient = current_orient

                    if len(full_tgt_pts) >= 3:
                        A = np.array([rel_j3d[k] for k in full_tgt_pts.keys()])
                        B = np.array([full_tgt_pts[k] for k in full_tgt_pts.keys()])
                        centroid_A, centroid_B = np.mean(A, axis=0), np.mean(B, axis=0)
                        
                        H_mat = (A - centroid_A).T @ (B - centroid_B)
                        U, S, Vt = np.linalg.svd(H_mat)
                        R = Vt.T @ U.T
                        if np.linalg.det(R) < 0: 
                            Vt[2, :] *= -1
                            R = Vt.T @ U.T
                        
                        final_j3d = s_opt * (R @ (rel_j3d - centroid_A).T).T + centroid_B
                        final_orient = R @ current_orient

                    for k in range(21):
                        zi = final_j3d[k, 2]
                        final_j3d[k, 0], final_j3d[k, 1] = (u_px[k]-cx)*zi/fx, (v_px[k]-cy)*zi/fy

                    check_u = np.clip(u_px, 0, OUT_W - 1).astype(int)
                    check_v = np.clip(v_px, 0, OUT_H - 1).astype(int)
                    in_mask_count = np.sum(hand_mask[check_v, check_u] > 0)
                    in_mask_ratio = in_mask_count / 21.0
                    
                    is_valid_hand = False
                    if in_mask_ratio >= 0.9: is_valid_hand = True
                    elif in_mask_ratio >= 0.5 and current_det_score > 0.7: is_valid_hand = True
                    
                    if not is_valid_hand: continue

                    frame_candidates.append({
                        'side': side, 
                        'j3d': final_j3d, 
                        'j2d': np.stack([u_px, v_px], axis=-1),
                        'wrist_pos': final_j3d[0],
                        'orient': final_orient,
                        'finger_rot': pred_hand_pose_batch[h_idx]
                    })

            for side in [0, 1]:
                side_candidates = [c for c in frame_candidates if c['side'] == side]
                if not side_candidates: continue

                best_match = None
                if last_landmarks_3d[side] is not None:
                    dists = [np.linalg.norm(c['j3d'][0] - last_landmarks_3d[side][0]) for c in side_candidates]
                    min_idx = np.argmin(dists)
                    if dists[min_idx] < TRACKING_DIST_THR:
                        best_match = side_candidates[min_idx]
                
                if best_match is None:
                    best_match = sorted(side_candidates, key=lambda x: x['j3d'][0, 2])[0]

                current_j3d = best_match['j3d']
                
                if last_landmarks_3d[side] is not None:
                    smoothed_j3d = SMOOTHING_ALPHA * current_j3d + (1 - SMOOTHING_ALPHA) * last_landmarks_3d[side]
                else:
                    smoothed_j3d = current_j3d

                new_landmarks_3d[t, f_idx, side] = smoothed_j3d
                new_landmarks_2d[t, f_idx, side] = best_match['j2d']
                
                new_wrist_orient[t, f_idx, side] = best_match['orient']
                new_wrist_pos[t, f_idx, side] = best_match['wrist_pos']
                new_finger_rot[t, f_idx, side] = best_match['finger_rot']
                
                last_landmarks_3d[side] = smoothed_j3d

    del cpm, hamer_model
    clean_gpu()
    t_end_s3 = time.time()
    print(f"\n -> Stage 3 Time: {t_end_s3 - t_start_s3:.2f} sec")

    save_dir = os.path.dirname(save_path)
    if not os.path.exists(save_dir):
        try:
            os.makedirs(save_dir, exist_ok=True)
            print(f"DEBUG: Created directory: {save_dir}")
        except OSError as e:
            print(f"DEBUG: Failed to create directory. Error: {e}")
            
    # --- ファイル保存 ---
    print(">>> Saving results...")
    t_start_save = time.time()
    np.savez_compressed(save_path, 
                        task_array=new_task_array, 
                        intrinsics=new_intrinsics,
                        extrinsics=new_extrinsics, 
                        landmarks_3d=new_landmarks_3d, 
                        landmarks_2d=new_landmarks_2d,
                        wrist_orient=new_wrist_orient,
                        wrist_pos=new_wrist_pos,       
                        finger_rot=new_finger_rot)
    t_end_save = time.time()
    print(f" -> Save Time: {t_end_save - t_start_save:.2f} sec")
    
    file_total_time = time.time() - file_start_time
    print(f"\n[DONE] Saved {filename}")
    print(f"------------------------------------------")
    print(f"Total Time for this file: {file_total_time:.2f} sec")
    print(f"------------------------------------------")

print("\nAll files processed successfully.")

# import os
# # WSL2等でのレンダリングエラー対策
# os.environ['PYOPENGL_PLATFORM'] = 'egl'

# import numpy as np
# import cv2
# import torch
# import gc
# import time
# from pathlib import Path

# # --- モデル関連のインポート ---
# from depth_anything_3.api import DepthAnything3
# from hamer.models import load_hamer, DEFAULT_CHECKPOINT
# from hamer.utils import recursive_to
# from hamer.datasets.vitdet_dataset import ViTDetDataset
# from vitpose_model import ViTPoseModel
# from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
# from detectron2.config import LazyConfig
# import hamer
# import glob

# # ==========================================
# # 0. 設定 (Configuration)
# # ==========================================
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# # パス設定
# INPUT_DIR = "/mnt/e/Document/SELEN/data/raw/pick_up_the_cylinder_20260107_204658"
# OUTPUT_DIR = "/mnt/e/Document/SELEN/data/processed/pick_up_the_cylinder_20260107_204658"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# TARGET_FILES = [os.path.basename(f) for f in glob.glob(os.path.join(INPUT_DIR, "*.npz"))]
# TARGET_FILES.sort()

# # パラメータ (元のコード通り)
# OUT_H, OUT_W = 280, 504 
# FINGER_WIDTH_M = 0.015 
# FRAME_STEP = 1         
# SMOOTHING_ALPHA = 0.75
# MAX_HAND_DEPTH = 5.0    
# TRACKING_DIST_THR = 0.8 

# # ==========================================
# # ユーティリティ: メモリ解放
# # ==========================================
# def clean_gpu():
#     """GPUメモリを強制的に解放する"""
#     torch.cuda.empty_cache()
#     gc.collect()

# def calculate_iou(box1, box2):
#     """IoU計算ロジック (元のコード通り)"""
#     xA = max(box1[0], box2[0])
#     yA = max(box1[1], box2[1])
#     xB = min(box1[2], box2[2])
#     yB = min(box1[3], box2[3])
#     interArea = max(0, xB - xA) * max(0, yB - yA)
#     if interArea == 0: return 0.0
#     box1Area = (box1[2] - box1[0]) * (box1[3] - box1[1])
#     box2Area = (box2[2] - box2[0]) * (box2[3] - box2[1])
#     iou = interArea / float(box1Area + box2Area - interArea)
#     return iou

# # ==========================================
# # メイン処理ループ
# # ==========================================
# print(f"Found {len(TARGET_FILES)} files to process.")

# for file_idx, filename in enumerate(TARGET_FILES):
#     input_path = os.path.join(INPUT_DIR, filename)
#     save_path = os.path.join(OUTPUT_DIR, filename)

#     if os.path.exists(save_path):
#         print(f"[{file_idx+1}/{len(TARGET_FILES)}] Skipping {filename}: Already processed.")
#         continue

#     print(f"\n==========================================")
#     print(f"[{file_idx+1}/{len(TARGET_FILES)}] Processing File: {filename}")
#     print(f"==========================================")

#     # 1. データロード & 画像展開
#     try:
#         data_load = np.load(input_path)
#         if 'video' not in data_load:
#             print(f"Error: 'video' key not found.")
#             continue
#         raw_video = data_load['video']
#     except Exception as e:
#         print(f"Error loading {filename}: {e}")
#         continue

#     if raw_video.ndim == 4: raw_video = raw_video[np.newaxis, ...]
#     raw_video = raw_video[:, ::FRAME_STEP]
    
#     n_tasks, n_frames = raw_video.shape[0], raw_video.shape[1]
    
#     # 画像をメモリ(RAM)に展開しておく
#     print(">>> Pre-loading images to RAM...")
#     all_frames_rgb = []
#     all_frames_bgr = []
#     for t in range(n_tasks):
#         t_rgb, t_bgr = [], []
#         for f in range(n_frames):
#             frame_raw = raw_video[t, f]
#             rgb = cv2.resize(frame_raw, (OUT_W, OUT_H))
#             bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
#             t_rgb.append(rgb)
#             t_bgr.append(bgr)
#         all_frames_rgb.append(t_rgb)
#         all_frames_bgr.append(t_bgr)

#     # 中間結果保存用 (RAM)
#     res_depth = [[None]*n_frames for _ in range(n_tasks)]
#     res_detect = [[None]*n_frames for _ in range(n_tasks)]

#     # 最終結果保存用
#     new_landmarks_3d = np.zeros((n_tasks, n_frames, 2, 21, 3), dtype=np.float32)
#     new_landmarks_2d = np.zeros((n_tasks, n_frames, 2, 21, 2), dtype=np.float32)
#     # 【追加】手首の3D位置 (Task, Frame, Side, 3)
#     new_wrist_pos = np.zeros((n_tasks, n_frames, 2, 3), dtype=np.float32)


#     # 【追加】指の関節回転角 (Task, Frame, Side, 15, 3, 3) 
#     # MANO形式では手首を除いた15個の関節回転が含まれます
#     new_finger_rot = np.zeros((n_tasks, n_frames, 2, 15, 3, 3), dtype=np.float32)
#     for idx in range(15):
#         new_finger_rot[:, :, :, idx, :, :] = np.eye(3, dtype=np.float32)
#     # 【追加】手首の向き保存用 (Task, Frame, Side, 3, 3)
#     # 回転行列なので単位行列(eye)で初期化しておくと安全です
#     new_wrist_orient = np.zeros((n_tasks, n_frames, 2, 3, 3), dtype=np.float32)
#     for i in range(2):
#         new_wrist_orient[:, :, i, :, :] = np.eye(3, dtype=np.float32)

#     new_task_array = np.zeros((n_tasks, n_frames, 5, OUT_H, OUT_W), dtype=np.float32)
#     new_intrinsics = np.zeros((n_tasks, n_frames, 3, 3), dtype=np.float32)
#     new_extrinsics = np.zeros((n_tasks, n_frames, 4, 4), dtype=np.float32)
#     new_extrinsics[:] = np.eye(4, dtype=np.float32)

#     # ----------------------------------------------------------------------
#     # STAGE 1: Depth Estimation (Depth Anything)
#     # ----------------------------------------------------------------------
#     print("\n>>> [Stage 1] Depth Estimation...")
#     clean_gpu()
    
#     device = torch.device(DEVICE)
#     da3_base = DepthAnything3.from_pretrained("depth-anything/da3-base").to(device).eval()
#     da3_metric = DepthAnything3.from_pretrained("depth-anything/da3metric-large").to(device).eval()
    
#     with torch.no_grad():
#         for t in range(n_tasks):
#             bs = 32
#             for i in range(0, n_frames, bs):
#                 batch_rgb = all_frames_rgb[t][i : i+bs]
#                 if not batch_rgb: continue
                
#                 preds_base = da3_base.inference(batch_rgb)
#                 preds_metric = da3_metric.inference(batch_rgb)
                
#                 for j, _ in enumerate(batch_rgb):
#                     f_idx = i + j
                    
#                     depth_m = preds_metric.depth[j]
#                     conf = preds_metric.conf[j] if preds_metric.conf is not None else np.ones((OUT_H, OUT_W), dtype=np.float32)
#                     conf = cv2.resize(conf, (OUT_W, OUT_H))
                    
#                     K = preds_base.intrinsics[j] if preds_base.intrinsics is not None else np.eye(3)
#                     ext = preds_base.extrinsics[j] if preds_base.extrinsics is not None else np.eye(4)
#                     if ext.shape == (3, 4):
#                         ext_4x4 = np.eye(4, dtype=np.float32)
#                         ext_4x4[:3, :4] = ext
#                         ext = ext_4x4
                    
#                     res_depth[t][f_idx] = {'depth': depth_m, 'K': K}
                    
#                     rgb_norm = batch_rgb[j].transpose(2, 0, 1).astype(np.float32) / 255.0
#                     new_task_array[t, f_idx] = np.concatenate([rgb_norm, depth_m[np.newaxis], conf[np.newaxis]], axis=0)
#                     new_intrinsics[t, f_idx] = K
#                     new_extrinsics[t, f_idx] = ext
                
#                 print(f"\r   Task {t}: Depth {min(i+bs, n_frames)}/{n_frames}", end="")
    
#     del da3_base, da3_metric
#     clean_gpu()
#     print(" -> Done.")

#     # ----------------------------------------------------------------------
#     # STAGE 2: Hand Detection (Detectron2 ViTDet-H)
#     # ----------------------------------------------------------------------
#     print("\n>>> [Stage 2] Hand Detection (ViTDet-H)...")
    
#     det_cfg_path = Path(hamer.__file__).parent / 'configs' / 'cascade_mask_rcnn_vitdet_h_75ep.py'
#     det_cfg = LazyConfig.load(str(det_cfg_path))
#     det_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
#     det_cfg.train.device = "cuda"
#     detector = DefaultPredictor_Lazy(det_cfg)
    
#     for t in range(n_tasks):
#         for f_idx in range(n_frames):
#             frame_bgr = all_frames_bgr[t][f_idx]
            
#             det_out = detector(frame_bgr)
#             instances = det_out['instances'].to("cpu")
            
#             valid_idx = (instances.pred_classes == 0) & (instances.scores > 0.15)
            
#             if valid_idx.any():
#                 res_detect[t][f_idx] = {
#                     'boxes': instances.pred_boxes.tensor[valid_idx].numpy(),
#                     'masks': instances.pred_masks[valid_idx].numpy(),
#                     'scores': instances.scores[valid_idx].numpy()
#                 }
            
#             if f_idx % 5 == 0:
#                 print(f"\r   Task {t}: Detection {f_idx+1}/{n_frames}", end="")

#     del detector
#     clean_gpu()
#     print(" -> Done.")

#     # ----------------------------------------------------------------------
#     # STAGE 3: ViTPose & HaMeR
#     # ----------------------------------------------------------------------
#     print("\n>>> [Stage 3] ViTPose & HaMeR Inference...")
    
#     cpm = ViTPoseModel(device)
#     hamer_model, hamer_cfg = load_hamer(DEFAULT_CHECKPOINT)
#     hamer_model = hamer_model.to(device).eval()
    
#     for t in range(n_tasks):
#         last_landmarks_3d = {0: None, 1: None}
        
#         for f_idx in range(n_frames):
#             print(f"\r   Task {t}: Processing {f_idx+1}/{n_frames}", end="")
            
#             depth_data = res_depth[t][f_idx]
#             det_data = res_detect[t][f_idx]
#             if det_data is None or depth_data is None: continue
            
#             full_depth_m = depth_data['depth']
#             K = depth_data['K']
#             fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            
#             pred_bboxes = det_data['boxes']
#             pred_masks = det_data['masks']
#             pred_scores = det_data['scores']
            
#             real_hand_indices = []
#             for m_i, mask in enumerate(pred_masks):
#                 median_depth = np.median(full_depth_m[mask])
#                 if 0.1 < median_depth < MAX_HAND_DEPTH:
#                     real_hand_indices.append(m_i)
            
#             if not real_hand_indices: continue
            
#             frame_rgb = all_frames_rgb[t][f_idx]
#             vit_in_bboxes = [np.concatenate([pred_bboxes[ri:ri+1], pred_scores[ri:ri+1, None]], axis=1) for ri in real_hand_indices]
#             vit_out = cpm.predict_pose(frame_rgb, vit_in_bboxes)
            
#             bboxes_list, sides_list, masks_list, scores_list = [], [], [], []
            
#             for v_i, p in enumerate(vit_out):
#                 orig_idx = real_hand_indices[v_i]
#                 hand_candidates = []
#                 for detected_side, keyp in [(0, p['keypoints'][-42:-21]), (1, p['keypoints'][-21:])]:
#                     valid_mask = keyp[:, 2] > 0.2
#                     if np.sum(valid_mask) > 3: 
#                         bbox = [keyp[:,0].min(), keyp[:,1].min(), keyp[:,0].max(), keyp[:,1].max()]
#                         conf_score = np.sum(keyp[:, 2][valid_mask])
#                         hand_candidates.append({
#                             'side': detected_side,
#                             'bbox': bbox,
#                             'score': conf_score,
#                             'mask_idx': orig_idx
#                         })

#                 final_hands = []
#                 if len(hand_candidates) == 2:
#                     h1, h2 = hand_candidates[0], hand_candidates[1]
#                     iou = calculate_iou(h1['bbox'], h2['bbox'])
#                     if iou > 0.6:
#                         winner = h1 if h1['score'] > h2['score'] else h2
#                         final_hands.append(winner)
#                     else:
#                         final_hands.append(h1)
#                         final_hands.append(h2)
#                 elif len(hand_candidates) == 1:
#                     final_hands.append(hand_candidates[0])

#                 for h in final_hands:
#                     bboxes_list.append(h['bbox'])
#                     sides_list.append(h['side'])
#                     masks_list.append(pred_masks[h['mask_idx']])
#                     scores_list.append(pred_scores[h['mask_idx']])

#             if not bboxes_list: continue
            
#             # --- HaMeR 推論 ---
#             dataset = ViTDetDataset(hamer_cfg, all_frames_bgr[t][f_idx], np.array(bboxes_list), np.array(sides_list), rescale_factor=2.0)
#             loader = torch.utils.data.DataLoader(dataset, batch_size=len(bboxes_list), shuffle=False)
            
#             frame_candidates = []
            
#             for batch in loader:
#                 batch = recursive_to(batch, device)
#                 with torch.no_grad():
#                     out, pred_param = hamer_model(batch)
                
#                 joints_3d_rel_raw = out['pred_keypoints_3d'].cpu().numpy()
#                 joints_2d_norm = out['pred_keypoints_2d'].cpu().numpy()
                
#                 # 【追加】向き（Orientation）を取得してCPU/Numpyへ
#                 # global_orient shape: (Batch, 1, 3, 3)
#                 pred_orient_batch = pred_param['global_orient'].detach().cpu().numpy()
#                 pred_hand_pose_batch = pred_param['hand_pose'].detach().cpu().numpy()   # (B, 15, 3, 3)
#                 for h_idx in range(len(bboxes_list)):
#                     side = sides_list[h_idx]
#                     box_c, box_s = batch["box_center"][h_idx].cpu().numpy(), batch["box_size"][h_idx].cpu().numpy()
#                     hand_mask = masks_list[h_idx]
#                     current_det_score = scores_list[h_idx]
                    
#                     # 【追加】この手のOrientationを取得
#                     current_orient = pred_orient_batch[h_idx, 0] # (3, 3) Matrix

#                     u_px = joints_2d_norm[h_idx, :, 0] * box_s + box_c[0]
#                     v_px = joints_2d_norm[h_idx, :, 1] * box_s + box_c[1]

#                     rel_j3d = joints_3d_rel_raw[h_idx].copy()
#                     rel_j3d -= rel_j3d[0] 

#                     # Occulusion handling & Scale Opt (Simplified logic injection)
#                     valid_tgt_indices = []
#                     for k in range(21):
#                         ui, vi = int(np.clip(u_px[k], 0, OUT_W-1)), int(np.clip(v_px[k], 0, OUT_H-1))
#                         if hand_mask[vi, ui] == 0 or full_depth_m[vi, ui] <= 0: continue
#                         dynamic_threshold = (FINGER_WIDTH_M * fx) / full_depth_m[vi, ui]
                        
#                         is_occluded = False
#                         for other_idx in valid_tgt_indices:
#                             dist_2d = np.linalg.norm([u_px[k] - u_px[other_idx], v_px[k] - v_px[other_idx]])
#                             if dist_2d < dynamic_threshold:
#                                 if rel_j3d[k, 2] > rel_j3d[other_idx, 2]: is_occluded = True; break
#                                 elif rel_j3d[other_idx, 2] > rel_j3d[k, 2]: valid_tgt_indices.remove(other_idx); break
#                         if not is_occluded: valid_tgt_indices.append(k)

#                     full_tgt_pts = {}
#                     for k in valid_tgt_indices:
#                         safe_u = int(np.clip(u_px[k], 0, OUT_W - 1))
#                         safe_v = int(np.clip(v_px[k], 0, OUT_H - 1))
#                         z_val = full_depth_m[safe_v, safe_u]
#                         pt = np.array([
#                             (u_px[k] - cx) * z_val / fx,
#                             (v_px[k] - cy) * z_val / fy,
#                             z_val
#                         ])
#                         full_tgt_pts[k] = pt
                        
#                     HAND_EDGES = [(0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8), (0,9), (9,10), (10,11), (11,12), (0,13), (13,14), (14,15), (15,16), (0,17), (17,18), (18,19), (19,20)]
#                     src_bones, tgt_bones = [], []
#                     for i1, i2 in HAND_EDGES:
#                         if i1 in full_tgt_pts and i2 in full_tgt_pts:
#                             tgt_bones.append(np.linalg.norm(full_tgt_pts[i1] - full_tgt_pts[i2]))
#                             src_bones.append(np.linalg.norm(rel_j3d[i1] - rel_j3d[i2]))
#                     s_opt = 1.0

#                     if len(full_tgt_pts) >= 3:
#                         A = np.array([rel_j3d[k] for k in full_tgt_pts.keys()])
#                         B = np.array([full_tgt_pts[k] for k in full_tgt_pts.keys()])
#                         centroid_A, centroid_B = np.mean(A, axis=0), np.mean(B, axis=0)
#                         H_mat = (A - centroid_A).T @ (B - centroid_B)
#                         U, S, Vt = np.linalg.svd(H_mat)
#                         R = Vt.T @ U.T
#                         if np.linalg.det(R) < 0: Vt[2, :] *= -1; R = Vt.T @ U.T
#                         final_j3d = s_opt * (R @ (rel_j3d - centroid_A).T).T + centroid_B
#                     else:
#                         safe_u0 = int(np.clip(u_px[0], 0, OUT_W - 1))
#                         safe_v0 = int(np.clip(v_px[0], 0, OUT_H - 1))
#                         val_at_wrist = full_depth_m[safe_v0, safe_u0]
                        
#                         if val_at_wrist > 0:
#                             z_wrist = val_at_wrist
#                         else:
#                             if np.any(hand_mask > 0):
#                                 z_wrist = np.median(full_depth_m[hand_mask > 0])
#                             else:
#                                 z_wrist = 0.5 

#                         final_j3d = rel_j3d * s_opt + np.array([
#                             (u_px[0] - cx) * z_wrist / fx, 
#                             (v_px[0] - cy) * z_wrist / fy, 
#                             z_wrist
#                         ])

#                     for k in range(21):
#                         zi = final_j3d[k, 2]
#                         final_j3d[k, 0], final_j3d[k, 1] = (u_px[k]-cx)*zi/fx, (v_px[k]-cy)*zi/fy

#                     check_u = np.clip(u_px, 0, OUT_W - 1).astype(int)
#                     check_v = np.clip(v_px, 0, OUT_H - 1).astype(int)
#                     in_mask_count = np.sum(hand_mask[check_v, check_u] > 0)
#                     in_mask_ratio = in_mask_count / 21.0
                    
#                     is_valid_hand = False
#                     if in_mask_ratio >= 0.9: is_valid_hand = True
#                     elif in_mask_ratio >= 0.5 and current_det_score > 0.7: is_valid_hand = True
                    
#                     if not is_valid_hand: continue

#                     # 【追加】候補辞書に orient を追加
#                     frame_candidates.append({
#                         'side': side, 
#                         'j3d': final_j3d, 
#                         'j2d': np.stack([u_px, v_px], axis=-1),
#                         'wrist_pos': final_j3d[0],
#                         'orient': current_orient,
#                         'finger_rot': pred_hand_pose_batch[h_idx]
#                     })

#             # --- トラッキング & 平滑化 ---
#             for side in [0, 1]:
#                 side_candidates = [c for c in frame_candidates if c['side'] == side]
#                 if not side_candidates: continue

#                 best_match = None
#                 if last_landmarks_3d[side] is not None:
#                     dists = [np.linalg.norm(c['j3d'][0] - last_landmarks_3d[side][0]) for c in side_candidates]
#                     min_idx = np.argmin(dists)
#                     if dists[min_idx] < TRACKING_DIST_THR:
#                         best_match = side_candidates[min_idx]
                
#                 if best_match is None:
#                     best_match = sorted(side_candidates, key=lambda x: x['j3d'][0, 2])[0]

#                 current_j3d = best_match['j3d']
                
#                 # 平滑化 (3D座標のみ。回転行列の線形補間は歪むため、ここでは生の値を使用します)
#                 if last_landmarks_3d[side] is not None:
#                     smoothed_j3d = SMOOTHING_ALPHA * current_j3d + (1 - SMOOTHING_ALPHA) * last_landmarks_3d[side]
#                 else:
#                     smoothed_j3d = current_j3d

#                 new_landmarks_3d[t, f_idx, side] = smoothed_j3d
#                 new_landmarks_2d[t, f_idx, side] = best_match['j2d']
                
#                 # 【追加】向き、手首位置、指の関節回転を保存
#                 new_wrist_orient[t, f_idx, side] = best_match['orient']
#                 new_wrist_pos[t, f_idx, side] = best_match['wrist_pos']
#                 new_finger_rot[t, f_idx, side] = best_match['finger_rot']
                
#                 last_landmarks_3d[side] = smoothed_j3d

#     del cpm, hamer_model
#     clean_gpu()
#     print(" -> Done.")
#     save_dir = os.path.dirname(save_path)

#     # Pythonから見て「無い」と判断されたら、強制的に作る
#     if not os.path.exists(save_dir):
#         try:
#             os.makedirs(save_dir, exist_ok=True)
#             print(f"DEBUG: Created directory: {save_dir}")
#         except OSError as e:
#             print(f"DEBUG: Failed to create directory. Error: {e}")
#     # --- ファイル保存 ---
#     save_dir = os.path.dirname(save_path)
#     if not os.path.exists(save_dir):
#         os.makedirs(save_dir, exist_ok=True)

#     np.savez_compressed(save_path, 
#                         task_array=new_task_array, 
#                         intrinsics=new_intrinsics,
#                         extrinsics=new_extrinsics, 
#                         landmarks_3d=new_landmarks_3d, 
#                         landmarks_2d=new_landmarks_2d,
#                         wrist_orient=new_wrist_orient,
#                         wrist_pos=new_wrist_pos,       # 追加
#                         finger_rot=new_finger_rot) # 【追加】キー名: wrist_orient
#     print(f"\n[DONE] Saved {filename}")

# print("\nAll files processed successfully.")