# # # import numpy as np
# # # import cv2
# # # import torch
# # # import os
# # # from pathlib import Path

# # # # --- モデル関連のインポート ---
# # # from depth_anything_3.api import DepthAnything3
# # # from hamer.models import load_hamer, DEFAULT_CHECKPOINT
# # # from hamer.utils import recursive_to
# # # from hamer.datasets.vitdet_dataset import ViTDetDataset
# # # from vitpose_model import ViTPoseModel
# # # from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
# # # from detectron2.config import LazyConfig
# # # import hamer

# # # # ==========================================
# # # # 0. 設定 (Configuration)
# # # # ==========================================
# # # DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# # # PC_DATA_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/raw/pick_circle.npz"
# # # SAVE_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/processed/pick_circle.npz"
# # # os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

# # # OUT_H, OUT_W = 280, 504 
# # # FINGER_WIDTH_M = 0.015 
# # # device = torch.device(DEVICE)

# # # # ==========================================
# # # # 1. モデルロード
# # # # ==========================================
# # # print(f"--- Loading Models on {DEVICE} ---")
# # # da3_base = DepthAnything3.from_pretrained("depth-anything/da3-base").to(device).eval()
# # # da3_metric = DepthAnything3.from_pretrained("depth-anything/da3metric-large").to(device).eval()

# # # hamer_model, hamer_cfg = load_hamer(DEFAULT_CHECKPOINT)
# # # hamer_model = hamer_model.to(device).eval()
# # # cpm = ViTPoseModel(device)

# # # det_cfg_path = Path(hamer.__file__).parent / 'configs' / 'cascade_mask_rcnn_vitdet_h_75ep.py'
# # # det_cfg = LazyConfig.load(str(det_cfg_path))
# # # det_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
# # # detector = DefaultPredictor_Lazy(det_cfg)

# # # # ==========================================
# # # # 2. データ読み込み & 一括リサイズ
# # # # ==========================================
# # # print(f"Loading raw data from {PC_DATA_PATH}...")
# # # data_load = np.load(PC_DATA_PATH)
# # # raw_video = data_load['video']  # (n_tasks, n_frames, 720, 1280, 3)

# # # print(f"Resizing input images to {OUT_W}x{OUT_H}...")
# # # # メモリを節約しながら一括リサイズ (uint8のまま処理)
# # # task_array_raw = np.array([
# # #     [cv2.resize(frame, (OUT_W, OUT_H)) for frame in task] 
# # #     for task in raw_video
# # # ], dtype=np.uint8)

# # # del raw_video # メモリ解放

# # # n_tasks, n_frames = task_array_raw.shape[0], task_array_raw.shape[1]
# # # H, W = OUT_H, OUT_W

# # # # 保存用配列の初期化 (Processed用はすべて float32)
# # # new_landmarks_3d = np.zeros((n_tasks, n_frames, 2, 21, 3), dtype=np.float32)
# # # new_landmarks_2d = np.zeros((n_tasks, n_frames, 2, 21, 2), dtype=np.float32)
# # # new_task_array = np.zeros((n_tasks, n_frames, 5, OUT_H, OUT_W), dtype=np.float32)
# # # new_intrinsics = np.zeros((n_tasks, n_frames, 3, 3), dtype=np.float32)

# # # # ==========================================
# # # # 3. 再処理ループ
# # # # ==========================================
# # # for t in range(n_tasks):
# # #     # エピソードごとにトラッキング用キャッシュをリセット
# # #     last_landmarks_3d = {0: None, 1: None} # 0:左, 1:右

# # #     for f in range(n_frames):
# # #         print(f"\r>>> Processing Task {t}, Frame {f}...", end="")

# # #         frame_rgb = task_array_raw[t, f] 
# # #         frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

# # #         with torch.no_grad():
# # #             # A. 深度推定
# # #             preds_base = da3_base.inference([frame_rgb])
# # #             K = preds_base.intrinsics[0] if preds_base.intrinsics is not None else np.eye(3)
# # #             fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            
# # #             preds_metric = da3_metric.inference([frame_rgb])
# # #             full_depth_m = preds_metric.depth[0]

# # #         # 5チャンネル観測データの作成
# # #         rgb_norm = frame_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
# # #         depth_map = full_depth_m[np.newaxis].astype(np.float32)
# # #         conf_map = (cv2.resize(preds_metric.conf[0], (OUT_W, OUT_H))[np.newaxis] 
# # #                     if preds_metric.conf is not None else np.ones((1, OUT_H, OUT_W)))
        
# # #         new_task_array[t, f] = np.concatenate([rgb_norm, depth_map, conf_map], axis=0)
# # #         new_intrinsics[t, f] = K

# # #         # B. ハンド検出 & 解析
# # #         det_out = detector(frame_bgr)
# # #         valid_idx = (det_out['instances'].pred_classes == 0) & (det_out['instances'].scores > 0.5)
# # #         if not valid_idx.any(): continue

# # #         pred_bboxes = det_out['instances'].pred_boxes.tensor[valid_idx].cpu().numpy()
# # #         pred_masks = det_out['instances'].pred_masks[valid_idx].cpu().numpy()
# # #         vit_out = cpm.predict_pose(frame_rgb, [np.concatenate([pred_bboxes, det_out['instances'].scores[valid_idx].cpu().numpy()[:, None]], axis=1)])
# # #         # このフレームで見つかった手の候補を一時保存
# # #         frame_candidates = []

# # #         bboxes_list, sides_list, masks_list = [], [], []
# # #         for i, p in enumerate(vit_out):
# # #             for side, keyp in [(0, p['keypoints'][-42:-21]), (1, p['keypoints'][-21:])]:
# # #                 valid = keyp[:,2] > 0.6
# # #                 print(f" Hand side {side}, valid keypoints: {np.sum(valid)}")
# # #                 if np.sum(valid) > 3:
# # #                     bboxes_list.append([keyp[:,0].min(), keyp[:,1].min(), keyp[:,0].max(), keyp[:,1].max()])
# # #                     sides_list.append(side)
# # #                     masks_list.append(pred_masks[i])

# # #         if len(bboxes_list) == 0:
# # #             continue

# # #         dataset = ViTDetDataset(hamer_cfg, frame_bgr, np.array(bboxes_list), np.array(sides_list), rescale_factor=2.0)
# # #         loader = torch.utils.data.DataLoader(dataset, batch_size=len(bboxes_list))

# # #         for batch in loader:
# # #             batch = recursive_to(batch, device)
# # #             with torch.no_grad():
# # #                 out = hamer_model(batch)

# # #             joints_3d_rel_raw = out['pred_keypoints_3d'].cpu().numpy()
# # #             joints_2d_norm = out['pred_keypoints_2d'].cpu().numpy()

# # #             for h_idx in range(len(bboxes_list)):
# # #                 side = sides_list[h_idx]
# # #                 box_c, box_s = batch["box_center"][h_idx].cpu().numpy(), batch["box_size"][h_idx].cpu().numpy()
# # #                 hand_mask = masks_list[h_idx]

# # #                 u_px = joints_2d_norm[h_idx, :, 0] * box_s + box_c[0]
# # #                 v_px = joints_2d_norm[h_idx, :, 1] * box_s + box_c[1]

# # #                 rel_j3d = joints_3d_rel_raw[h_idx].copy()
# # #                 rel_j3d -= rel_j3d[0] # 手首原点

# # #                 # 3D座標復元ロジック
# # #                 valid_tgt_indices = []
# # #                 for i in range(21):
# # #                     ui, vi = int(np.clip(u_px[i], 0, W-1)), int(np.clip(v_px[i], 0, H-1))
# # #                     if hand_mask[vi, ui] == 0 or full_depth_m[vi, ui] <= 0: continue
                    
# # #                     dynamic_threshold = (FINGER_WIDTH_M * fx) / full_depth_m[vi, ui]
# # #                     is_occluded = False
# # #                     for other_idx in valid_tgt_indices:
# # #                         dist_2d = np.linalg.norm([u_px[i] - u_px[other_idx], v_px[i] - v_px[other_idx]])
# # #                         if dist_2d < dynamic_threshold:
# # #                             if rel_j3d[i, 2] > rel_j3d[other_idx, 2]: is_occluded = True; break
# # #                             elif rel_j3d[other_idx, 2] > rel_j3d[i, 2]: valid_tgt_indices.remove(other_idx); break
# # #                     if not is_occluded: valid_tgt_indices.append(i)

# # #                 full_tgt_pts = {}
# # #                 for i in valid_tgt_indices:
# # #                     zi = full_depth_m[int(v_px[i]), int(u_px[i])]
# # #                     full_tgt_pts[i] = np.array([(u_px[i]-cx)*zi/fx, (v_px[i]-cy)*zi/fy, zi])

# # #                 # スケール係数 s_opt の計算
# # #                 HAND_EDGES = [(0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8), (0,9), (9,10), (10,11), (11,12), (0,13), (13,14), (14,15), (15,16), (0,17), (17,18), (18,19), (19,20)]
# # #                 src_bones, tgt_bones = [], []
# # #                 for i1, i2 in HAND_EDGES:
# # #                     if i1 in full_tgt_pts and i2 in full_tgt_pts:
# # #                         tgt_bones.append(np.linalg.norm(full_tgt_pts[i1] - full_tgt_pts[i2]))
# # #                         src_bones.append(np.linalg.norm(rel_j3d[i1] - rel_j3d[i2]))
                
# # #                 s_opt = np.clip(np.mean(tgt_bones)/np.mean(src_bones), 1.0, 1.4) if src_bones else 1.1

# # #                 if len(full_tgt_pts) >= 3:
# # #                     A, B = np.array([rel_j3d[i] for i in full_tgt_pts.keys()]), np.array([full_tgt_pts[i] for i in full_tgt_pts.keys()])
# # #                     centroid_A, centroid_B = np.mean(A, axis=0), np.mean(B, axis=0)
# # #                     H_mat = (A - centroid_A).T @ (B - centroid_B)
# # #                     U, S, Vt = np.linalg.svd(H_mat)
# # #                     R = Vt.T @ U.T
# # #                     if np.linalg.det(R) < 0: Vt[2, :] *= -1; R = Vt.T @ U.T
# # #                     final_j3d = s_opt * (R @ (rel_j3d - centroid_A).T).T + centroid_B
# # #                 else:
# # #                     z_wrist = full_depth_m[int(v_px[0]), int(u_px[0])] if full_depth_m[int(v_px[0]), int(u_px[0])] > 0 else np.median(full_depth_m[hand_mask > 0])
# # #                     final_j3d = rel_j3d * s_opt + np.array([(u_px[0]-cx)*z_wrist/fx, (v_px[0]-cy)*z_wrist/fy, z_wrist])

# # #                 # レイ吸着補正
# # #                 for i in range(21):
# # #                     zi = final_j3d[i, 2]
# # #                     final_j3d[i, 0], final_j3d[i, 1] = (u_px[i]-cx)*zi/fx, (v_px[i]-cy)*zi/fy

# # #                 frame_candidates.append({'side': side, 'j3d': final_j3d, 'j2d': np.stack([u_px, v_px], axis=-1)})

# # #         # --- 最短距離マッチング (Tracking) ---
# # #         for side in [0, 1]:
# # #             side_candidates = [c for c in frame_candidates if c['side'] == side]
# # #             if not side_candidates: continue

# # #             best_match = None
# # #             if last_landmarks_3d[side] is not None:
# # #                 dists = [np.linalg.norm(c['j3d'][0] - last_landmarks_3d[side][0]) for c in side_candidates]
# # #                 min_idx = np.argmin(dists)
# # #                 if dists[min_idx] < 0.3: # 30cm以内の移動なら追跡
# # #                     best_match = side_candidates[min_idx]
            
# # #             if best_match is None: # キャッシュがないか、飛びすぎている場合は最も確信度が高いものを採用
# # #                 best_match = side_candidates[0]

# # #             new_landmarks_3d[t, f, side] = best_match['j3d']
# # #             new_landmarks_2d[t, f, side] = best_match['j2d']
# # #             last_landmarks_3d[side] = best_match['j3d']

# # # # ==========================================
# # # # 4. 集約保存
# # # # ==========================================
# # # np.savez_compressed(SAVE_PATH, 
# # #                     task_array=new_task_array, 
# # #                     intrinsics=new_intrinsics, 
# # #                     landmarks_3d=new_landmarks_3d, 
# # #                     landmarks_2d=new_landmarks_2d)
# # # print(f"\n\n[DONE] Saved processed data to {SAVE_PATH}")


# # import numpy as np
# # import cv2
# # import torch
# # import os
# # from pathlib import Path

# # # --- モデル関連のインポート ---
# # from depth_anything_3.api import DepthAnything3
# # from hamer.models import load_hamer, DEFAULT_CHECKPOINT
# # from hamer.utils import recursive_to
# # from hamer.datasets.vitdet_dataset import ViTDetDataset
# # from vitpose_model import ViTPoseModel
# # from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
# # from detectron2.config import LazyConfig
# # import hamer

# # # ==========================================
# # # 0. 設定 (Configuration)
# # # ==========================================
# # DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# # PC_DATA_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/raw/pick_circle.npz"
# # SAVE_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/processed/pick_circle.npz"
# # os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

# # OUT_H, OUT_W = 280, 504 
# # FINGER_WIDTH_M = 0.015 
# # device = torch.device(DEVICE)

# # # --- パラメータ調整 ---
# # SMOOTHING_ALPHA = 0.4  # 指の平滑化: 1.0で平滑化なし。小さいほど滑らかだが遅延増。
# # MAX_HAND_DEPTH = 2.5   # 誤反応防止: カメラから2.5m以上離れた「手」は無視。
# # TRACKING_DIST_THR = 0.3 # 手首の移動距離が30cm以内なら同一の手とみなす。

# # # ==========================================
# # # 1. モデルロード
# # # ==========================================
# # print(f"--- Loading Models on {DEVICE} ---")
# # da3_base = DepthAnything3.from_pretrained("depth-anything/da3-base").to(device).eval()
# # da3_metric = DepthAnything3.from_pretrained("depth-anything/da3metric-large").to(device).eval()

# # hamer_model, hamer_cfg = load_hamer(DEFAULT_CHECKPOINT)
# # hamer_model = hamer_model.to(device).eval()
# # cpm = ViTPoseModel(device)

# # det_cfg_path = Path(hamer.__file__).parent / 'configs' / 'cascade_mask_rcnn_vitdet_h_75ep.py'
# # det_cfg = LazyConfig.load(str(det_cfg_path))
# # det_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
# # detector = DefaultPredictor_Lazy(det_cfg)

# # # ==========================================
# # # 2. データ準備
# # # ==========================================
# # print(f"Loading raw data from {PC_DATA_PATH}...")
# # data_load = np.load(PC_DATA_PATH)
# # raw_video = data_load['video'] 

# # n_tasks, n_frames = raw_video.shape[0], raw_video.shape[1]
# # H, W = OUT_H, OUT_W

# # # 保存用配列
# # new_landmarks_3d = np.zeros((n_tasks, n_frames, 2, 21, 3), dtype=np.float32)
# # new_landmarks_2d = np.zeros((n_tasks, n_frames, 2, 21, 2), dtype=np.float32)
# # new_task_array = np.zeros((n_tasks, n_frames, 5, OUT_H, OUT_W), dtype=np.float32)
# # new_intrinsics = np.zeros((n_tasks, n_frames, 3, 3), dtype=np.float32)

# # # ==========================================
# # # 3. 処理ループ
# # # ==========================================
# # for t in range(n_tasks):
# #     # エピソードごとにトラッキングと平滑化の状態をリセット
# #     last_landmarks_3d = {0: None, 1: None} # 0:左, 1:右

# #     for f in range(n_frames):
# #         print(f"\r>>> Processing Task {t}, Frame {f}...", end="")

# #         frame_raw = raw_video[t, f]
# #         frame_rgb = cv2.resize(frame_raw, (OUT_W, OUT_H))
# #         frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

# #         with torch.no_grad():
# #             # A. 深度推定
# #             preds_base = da3_base.inference([frame_rgb])
# #             print("preds_base.intrinsics",preds_base)
# #             K = preds_base.intrinsics[0] if preds_base.intrinsics is not None else np.eye(3)
# #             fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            
# #             preds_metric = da3_metric.inference([frame_rgb])
# #             full_depth_m = preds_metric.depth[0]

# #         # 5チャンネル観測
# #         rgb_norm = frame_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
# #         depth_map = full_depth_m[np.newaxis].astype(np.float32)
# #         conf_map = (cv2.resize(preds_metric.conf[0], (OUT_W, OUT_H))[np.newaxis] 
# #                     if preds_metric.conf is not None else np.ones((1, OUT_H, OUT_W)))
# #         new_task_array[t, f] = np.concatenate([rgb_norm, depth_map, conf_map], axis=0)
# #         new_intrinsics[t, f] = K

# #         # B. ハンド検出
# #         det_out = detector(frame_bgr)
# #         instances = det_out['instances']
# #         # 基本フィルタ: Score > 0.5 且つ クラスが人間
# #         valid_idx = (instances.pred_classes == 0) & (instances.scores > 0.5)
        
# #         if not valid_idx.any():
# #             continue

# #         pred_bboxes = instances.pred_boxes.tensor[valid_idx].cpu().numpy()
# #         pred_masks = instances.pred_masks[valid_idx].cpu().numpy()
# #         pred_scores = instances.scores[valid_idx].cpu().numpy()

# #         # --- 追加: 深度による「実物の手」判定 ---
# #         real_hand_indices = []
# #         for i, mask in enumerate(pred_masks):
# #             # マスク領域内のメディアン深度を計算
# #             median_depth = np.median(full_depth_m[mask])
# #             # 指定した距離（例: 2.5m）より遠い、または深度が0のものは「画像」や「背景」として除外
# #             if 0.1 < median_depth < MAX_HAND_DEPTH:
# #                 real_hand_indices.append(i)
        
# #         if not real_hand_indices:
# #             continue

# #         # 有効な手のみでViTPoseを実行
# #         vit_in_bboxes = [np.concatenate([pred_bboxes[i:i+1], pred_scores[i:i+1, None]], axis=1) for i in real_hand_indices]
# #         vit_out = cpm.predict_pose(frame_rgb, vit_in_bboxes)

# #         frame_candidates = []
        
# #         # HaMeR用のバッチ準備
# #         bboxes_list, sides_list, masks_list = [], [], []
# #         for i, p in enumerate(vit_out):
# #             orig_idx = real_hand_indices[i]
# #             for side, keyp in [(0, p['keypoints'][-42:-21]), (1, p['keypoints'][-21:])]:
# #                 valid = keyp[:,2] > 0.6
# #                 if np.sum(valid) > 3:
# #                     bboxes_list.append([keyp[:,0].min(), keyp[:,1].min(), keyp[:,0].max(), keyp[:,1].max()])
# #                     sides_list.append(side)
# #                     masks_list.append(pred_masks[orig_idx])

# #         if not bboxes_list:
# #             continue

# #         dataset = ViTDetDataset(hamer_cfg, frame_bgr, np.array(bboxes_list), np.array(sides_list), rescale_factor=2.0)
# #         loader = torch.utils.data.DataLoader(dataset, batch_size=len(bboxes_list))

# #         for batch in loader:
# #             batch = recursive_to(batch, device)
# #             with torch.no_grad():
# #                 out = hamer_model(batch)
            
# #             joints_3d_rel_raw = out['pred_keypoints_3d'].cpu().numpy()
# #             joints_2d_norm = out['pred_keypoints_2d'].cpu().numpy()

# #             for h_idx in range(len(bboxes_list)):
# #                 side = sides_list[h_idx]
# #                 box_c, box_s = batch["box_center"][h_idx].cpu().numpy(), batch["box_size"][h_idx].cpu().numpy()
# #                 hand_mask = masks_list[h_idx]

# #                 u_px = joints_2d_norm[h_idx, :, 0] * box_s + box_c[0]
# #                 v_px = joints_2d_norm[h_idx, :, 1] * box_s + box_c[1]

# #                 # --- 3D復元ロジック (前回のロジックを維持) ---
# #                 rel_j3d = joints_3d_rel_raw[h_idx].copy()
# #                 rel_j3d -= rel_j3d[0] 

# #                 valid_tgt_indices = []
# #                 for i in range(21):
# #                     ui, vi = int(np.clip(u_px[i], 0, W-1)), int(np.clip(v_px[i], 0, H-1))
# #                     if hand_mask[vi, ui] == 0 or full_depth_m[vi, ui] <= 0: continue
                    
# #                     dynamic_threshold = (FINGER_WIDTH_M * fx) / full_depth_m[vi, ui]
# #                     is_occluded = False
# #                     for other_idx in valid_tgt_indices:
# #                         dist_2d = np.linalg.norm([u_px[i] - u_px[other_idx], v_px[i] - v_px[other_idx]])
# #                         if dist_2d < dynamic_threshold:
# #                             if rel_j3d[i, 2] > rel_j3d[other_idx, 2]: is_occluded = True; break
# #                             elif rel_j3d[other_idx, 2] > rel_j3d[i, 2]: valid_tgt_indices.remove(other_idx); break
# #                     if not is_occluded: valid_tgt_indices.append(i)

# #                 full_tgt_pts = {i: np.array([(u_px[i]-cx)*full_depth_m[int(v_px[i]), int(u_px[i])]/fx, 
# #                                              (v_px[i]-cy)*full_depth_m[int(v_px[i]), int(u_px[i])]/fy, 
# #                                              full_depth_m[int(v_px[i]), int(u_px[i])]]) for i in valid_tgt_indices}

# #                 HAND_EDGES = [(0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8), (0,9), (9,10), (10,11), (11,12), (0,13), (13,14), (14,15), (15,16), (0,17), (17,18), (18,19), (19,20)]
# #                 src_bones, tgt_bones = [], []
# #                 for i1, i2 in HAND_EDGES:
# #                     if i1 in full_tgt_pts and i2 in full_tgt_pts:
# #                         tgt_bones.append(np.linalg.norm(full_tgt_pts[i1] - full_tgt_pts[i2]))
# #                         src_bones.append(np.linalg.norm(rel_j3d[i1] - rel_j3d[i2]))
                
# #                 s_opt = np.clip(np.mean(tgt_bones)/np.mean(src_bones), 1.0, 1.4) if src_bones else 1.1

# #                 if len(full_tgt_pts) >= 3:
# #                     A, B = np.array([rel_j3d[i] for i in full_tgt_pts.keys()]), np.array([full_tgt_pts[i] for i in full_tgt_pts.keys()])
# #                     centroid_A, centroid_B = np.mean(A, axis=0), np.mean(B, axis=0)
# #                     H_mat = (A - centroid_A).T @ (B - centroid_B)
# #                     U, S, Vt = np.linalg.svd(H_mat)
# #                     R = Vt.T @ U.T
# #                     if np.linalg.det(R) < 0: Vt[2, :] *= -1; R = Vt.T @ U.T
# #                     final_j3d = s_opt * (R @ (rel_j3d - centroid_A).T).T + centroid_B
# #                 else:
# #                     z_wrist = full_depth_m[int(v_px[0]), int(u_px[0])] if full_depth_m[int(v_px[0]), int(u_px[0])] > 0 else np.median(full_depth_m[hand_mask > 0])
# #                     final_j3d = rel_j3d * s_opt + np.array([(u_px[0]-cx)*z_wrist/fx, (v_px[0]-cy)*z_wrist/fy, z_wrist])

# #                 # レイ吸着
# #                 for i in range(21):
# #                     zi = final_j3d[i, 2]
# #                     final_j3d[i, 0], final_j3d[i, 1] = (u_px[i]-cx)*zi/fx, (v_px[i]-cy)*zi/fy

# #                 frame_candidates.append({'side': side, 'j3d': final_j3d, 'j2d': np.stack([u_px, v_px], axis=-1)})

# #         # --- トラッキング & 時間平滑化 (EMA) ---
# #         for side in [0, 1]:
# #             side_candidates = [c for c in frame_candidates if c['side'] == side]
# #             if not side_candidates:
# #                 continue

# #             best_match = None
# #             if last_landmarks_3d[side] is not None:
# #                 # 前フレームの座標との距離でマッチング
# #                 dists = [np.linalg.norm(c['j3d'][0] - last_landmarks_3d[side][0]) for c in side_candidates]
# #                 min_idx = np.argmin(dists)
# #                 if dists[min_idx] < TRACKING_DIST_THR:
# #                     best_match = side_candidates[min_idx]
            
# #             if best_match is None:
# #                 # 初回またはトラッキング途切れ時は最も手前（zが小さい）にあるものを採用
# #                 best_match = sorted(side_candidates, key=lambda x: x['j3d'][0, 2])[0]

# #             # --- 指数移動平均による平滑化 ---
# #             current_j3d = best_match['j3d']
# #             if last_landmarks_3d[side] is not None:
# #                 # 過去の値を ALPHA の割合で混ぜて滑らかにする
# #                 smoothed_j3d = SMOOTHING_ALPHA * current_j3d + (1 - SMOOTHING_ALPHA) * last_landmarks_3d[side]
# #             else:
# #                 smoothed_j3d = current_j3d

# #             new_landmarks_3d[t, f, side] = smoothed_j3d
# #             new_landmarks_2d[t, f, side] = best_match['j2d']
# #             last_landmarks_3d[side] = smoothed_j3d

# # # ==========================================
# # # 4. 保存
# # # ==========================================
# # np.savez_compressed(SAVE_PATH, 
# #                     task_array=new_task_array, 
# #                     intrinsics=new_intrinsics, 
# #                     landmarks_3d=new_landmarks_3d, 
# #                     landmarks_2d=new_landmarks_2d)
# # print(f"\n\n[DONE] Saved to {SAVE_PATH}")
import numpy as np
import cv2
import torch
import os
from pathlib import Path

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
PC_DATA_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/raw/pick_circle.npz"
SAVE_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/processed/pick_circle.npz"
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

OUT_H, OUT_W = 280, 504 
FINGER_WIDTH_M = 0.015 
device = torch.device(DEVICE)

# --- パラメータ調整 ---
FRAME_STEP = 1          # 5フレームごとにデータを間引く (0, 5, 10...)
BATCH_SIZE = 30         # Depthモデルに一度に入力するフレーム数
SMOOTHING_ALPHA = 0.6   # フレーム間隔が広いため、現在値を少し重視する設定
MAX_HAND_DEPTH = 2.5    
TRACKING_DIST_THR = 0.5 # 間隔が広いため、移動許容量を少し緩和

# ==========================================
# 1. モデルロード
# ==========================================
print(f"--- Loading Models on {DEVICE} ---")
da3_base = DepthAnything3.from_pretrained("depth-anything/da3-base").to(device).eval()
da3_metric = DepthAnything3.from_pretrained("depth-anything/da3metric-large").to(device).eval()

hamer_model, hamer_cfg = load_hamer(DEFAULT_CHECKPOINT)
hamer_model = hamer_model.to(device).eval()
cpm = ViTPoseModel(device)

det_cfg_path = Path(hamer.__file__).parent / 'configs' / 'cascade_mask_rcnn_vitdet_h_75ep.py'
det_cfg = LazyConfig.load(str(det_cfg_path))
det_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
detector = DefaultPredictor_Lazy(det_cfg)

# ==========================================
# 2. データ準備
# ==========================================
print(f"Loading raw data from {PC_DATA_PATH}...")
data_load = np.load(PC_DATA_PATH)

# ★データを間引く (全タスク, 5フレーム飛ばし)
raw_video = data_load['video'][:, ::FRAME_STEP]

n_tasks, n_frames = raw_video.shape[0], raw_video.shape[1]
H, W = OUT_H, OUT_W

print(f"Processing with FRAME_STEP={FRAME_STEP}. Total frames to process per task: {n_frames}")
print(f"Inference Batch Size: {BATCH_SIZE}")

# 保存用配列
new_landmarks_3d = np.zeros((n_tasks, n_frames, 2, 21, 3), dtype=np.float32)
new_landmarks_2d = np.zeros((n_tasks, n_frames, 2, 21, 2), dtype=np.float32)
new_task_array = np.zeros((n_tasks, n_frames, 5, OUT_H, OUT_W), dtype=np.float32)
new_intrinsics = np.zeros((n_tasks, n_frames, 3, 3), dtype=np.float32)

# ★追加: 外部パラメータ用配列 (4x4行列)
new_extrinsics = np.zeros((n_tasks, n_frames, 4, 4), dtype=np.float32)
# 初期値を単位行列にしておく
new_extrinsics[:] = np.eye(4, dtype=np.float32)

# ==========================================
# 3. 処理ループ
# ==========================================
for t in range(n_tasks):
    # エピソードごとにトラッキングと平滑化の状態をリセット
    last_landmarks_3d = {0: None, 1: None} # 0:左, 1:右

    # ★ バッチ処理ループ: BATCH_SIZE ずつ進める
    for f_start in range(0, n_frames, BATCH_SIZE):
        
        # バッチ用のフレームリストを作成
        batch_frames_rgb = []
        batch_indices = []
        batch_frames_bgr = [] # Detector用

        # BATCH_SIZE分だけフレームを収集
        for i in range(BATCH_SIZE):
            f_current = f_start + i
            if f_current >= n_frames:
                break
            
            frame_raw = raw_video[t, f_current]
            frame_rgb = cv2.resize(frame_raw, (OUT_W, OUT_H))
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            
            batch_frames_rgb.append(frame_rgb)
            batch_frames_bgr.append(frame_bgr)
            batch_indices.append(f_current)

        if not batch_frames_rgb:
            continue

        print(f"\r>>> Processing Task {t}, Batch Frames {batch_indices[0]} - {batch_indices[-1]} (Orig: {batch_indices[0]*FRAME_STEP})...", end="")

        # --- A. 深度推定 (バッチ推論) ---
        with torch.no_grad():
            preds_base_batch = da3_base.inference(batch_frames_rgb)
            preds_metric_batch = da3_metric.inference(batch_frames_rgb)
            # print("preds_base_batch",preds_base_batch) # デバッグ用

        # --- バッチ内の各フレームを順次処理 ---
        for i, f_idx in enumerate(batch_indices):
            frame_rgb = batch_frames_rgb[i]
            frame_bgr = batch_frames_bgr[i]

            # depth: [B, H, W]
            full_depth_m = preds_metric_batch.depth[i]
            
            # --- Intrinsics (内部パラメータ) の取得 ---
            if preds_base_batch.intrinsics is not None:
                K = preds_base_batch.intrinsics[i]
            else:
                K = np.eye(3)
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

            # --- Extrinsics (外部パラメータ) の取得 & 保存 ---
            # ★追加: 外部パラメータの取得処理
            if preds_base_batch.extrinsics is not None:
                ext = preds_base_batch.extrinsics[i]
                # 出力が 3x4 の場合は [0,0,0,1] を追加して 4x4 に変換
                if ext.shape == (3, 4):
                    ext_4x4 = np.eye(4, dtype=np.float32)
                    ext_4x4[:3, :4] = ext
                    new_extrinsics[t, f_idx] = ext_4x4
                else:
                    new_extrinsics[t, f_idx] = ext
            else:
                new_extrinsics[t, f_idx] = np.eye(4)

            # 5チャンネル観測データ保存
            rgb_norm = frame_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
            depth_map = full_depth_m[np.newaxis].astype(np.float32)
            
            if preds_metric_batch.conf is not None:
                conf_val = preds_metric_batch.conf[i]
                conf_map = cv2.resize(conf_val, (OUT_W, OUT_H))[np.newaxis]
            else:
                conf_map = np.ones((1, OUT_H, OUT_W), dtype=np.float32)

            new_task_array[t, f_idx] = np.concatenate([rgb_norm, depth_map, conf_map], axis=0)
            new_intrinsics[t, f_idx] = K

            # --- B. ハンド検出 (Detectron2) ---
            det_out = detector(frame_bgr)
            instances = det_out['instances']
            valid_idx = (instances.pred_classes == 0) & (instances.scores > 0.5)
            
            if not valid_idx.any():
                continue

            pred_bboxes = instances.pred_boxes.tensor[valid_idx].cpu().numpy()
            pred_masks = instances.pred_masks[valid_idx].cpu().numpy()
            pred_scores = instances.scores[valid_idx].cpu().numpy()

            # 深度による「実物の手」判定
            real_hand_indices = []
            for m_i, mask in enumerate(pred_masks):
                median_depth = np.median(full_depth_m[mask])
                if 0.1 < median_depth < MAX_HAND_DEPTH:
                    real_hand_indices.append(m_i)
            
            if not real_hand_indices:
                continue

            # ViTPose
            vit_in_bboxes = [np.concatenate([pred_bboxes[ri:ri+1], pred_scores[ri:ri+1, None]], axis=1) for ri in real_hand_indices]
            vit_out = cpm.predict_pose(frame_rgb, vit_in_bboxes)

            # HaMeR用のバッチ準備
            bboxes_list, sides_list, masks_list = [], [], []
            frame_candidates = []

            for v_i, p in enumerate(vit_out):
                orig_idx = real_hand_indices[v_i]
                for side, keyp in [(0, p['keypoints'][-42:-21]), (1, p['keypoints'][-21:])]:
                    valid = keyp[:,2] > 0.6
                    if np.sum(valid) > 3:
                        bboxes_list.append([keyp[:,0].min(), keyp[:,1].min(), keyp[:,0].max(), keyp[:,1].max()])
                        sides_list.append(side)
                        masks_list.append(pred_masks[orig_idx])

            if not bboxes_list:
                continue

            # HaMeR実行
            dataset = ViTDetDataset(hamer_cfg, frame_bgr, np.array(bboxes_list), np.array(sides_list), rescale_factor=2.0)
            loader = torch.utils.data.DataLoader(dataset, batch_size=len(bboxes_list))

            for batch in loader:
                batch = recursive_to(batch, device)
                with torch.no_grad():
                    out = hamer_model(batch)
                
                joints_3d_rel_raw = out['pred_keypoints_3d'].cpu().numpy()
                joints_2d_norm = out['pred_keypoints_2d'].cpu().numpy()

                for h_idx in range(len(bboxes_list)):
                    side = sides_list[h_idx]
                    box_c, box_s = batch["box_center"][h_idx].cpu().numpy(), batch["box_size"][h_idx].cpu().numpy()
                    hand_mask = masks_list[h_idx]

                    u_px = joints_2d_norm[h_idx, :, 0] * box_s + box_c[0]
                    v_px = joints_2d_norm[h_idx, :, 1] * box_s + box_c[1]

                    # --- 3D復元ロジック ---
                    rel_j3d = joints_3d_rel_raw[h_idx].copy()
                    rel_j3d -= rel_j3d[0] 

                    valid_tgt_indices = []
                    for k in range(21):
                        ui, vi = int(np.clip(u_px[k], 0, W-1)), int(np.clip(v_px[k], 0, H-1))
                        if hand_mask[vi, ui] == 0 or full_depth_m[vi, ui] <= 0: continue
                        
                        dynamic_threshold = (FINGER_WIDTH_M * fx) / full_depth_m[vi, ui]
                        is_occluded = False
                        for other_idx in valid_tgt_indices:
                            dist_2d = np.linalg.norm([u_px[k] - u_px[other_idx], v_px[k] - v_px[other_idx]])
                            if dist_2d < dynamic_threshold:
                                if rel_j3d[k, 2] > rel_j3d[other_idx, 2]: is_occluded = True; break
                                elif rel_j3d[other_idx, 2] > rel_j3d[k, 2]: valid_tgt_indices.remove(other_idx); break
                        if not is_occluded: valid_tgt_indices.append(k)

                    full_tgt_pts = {k: np.array([(u_px[k]-cx)*full_depth_m[int(v_px[k]), int(u_px[k])]/fx, 
                                                (v_px[k]-cy)*full_depth_m[int(v_px[k]), int(u_px[k])]/fy, 
                                                full_depth_m[int(v_px[k]), int(u_px[k])]]) for k in valid_tgt_indices}

                    HAND_EDGES = [(0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8), (0,9), (9,10), (10,11), (11,12), (0,13), (13,14), (14,15), (15,16), (0,17), (17,18), (18,19), (19,20)]
                    src_bones, tgt_bones = [], []
                    for i1, i2 in HAND_EDGES:
                        if i1 in full_tgt_pts and i2 in full_tgt_pts:
                            tgt_bones.append(np.linalg.norm(full_tgt_pts[i1] - full_tgt_pts[i2]))
                            src_bones.append(np.linalg.norm(rel_j3d[i1] - rel_j3d[i2]))
                    
                    s_opt = np.clip(np.mean(tgt_bones)/np.mean(src_bones), 1.0, 1.4) if src_bones else 1.1

                    if len(full_tgt_pts) >= 3:
                        A, B = np.array([rel_j3d[k] for k in full_tgt_pts.keys()]), np.array([full_tgt_pts[k] for k in full_tgt_pts.keys()])
                        centroid_A, centroid_B = np.mean(A, axis=0), np.mean(B, axis=0)
                        H_mat = (A - centroid_A).T @ (B - centroid_B)
                        U, S, Vt = np.linalg.svd(H_mat)
                        R = Vt.T @ U.T
                        if np.linalg.det(R) < 0: Vt[2, :] *= -1; R = Vt.T @ U.T
                        final_j3d = s_opt * (R @ (rel_j3d - centroid_A).T).T + centroid_B
                    else:
                        z_wrist = full_depth_m[int(v_px[0]), int(u_px[0])] if full_depth_m[int(v_px[0]), int(u_px[0])] > 0 else np.median(full_depth_m[hand_mask > 0])
                        final_j3d = rel_j3d * s_opt + np.array([(u_px[0]-cx)*z_wrist/fx, (v_px[0]-cy)*z_wrist/fy, z_wrist])

                    # レイ吸着
                    for k in range(21):
                        zi = final_j3d[k, 2]
                        final_j3d[k, 0], final_j3d[k, 1] = (u_px[k]-cx)*zi/fx, (v_px[k]-cy)*zi/fy

                    frame_candidates.append({'side': side, 'j3d': final_j3d, 'j2d': np.stack([u_px, v_px], axis=-1)})

            # --- トラッキング & 平滑化 ---
            for side in [0, 1]:
                side_candidates = [c for c in frame_candidates if c['side'] == side]
                if not side_candidates:
                    continue

                best_match = None
                if last_landmarks_3d[side] is not None:
                    dists = [np.linalg.norm(c['j3d'][0] - last_landmarks_3d[side][0]) for c in side_candidates]
                    min_idx = np.argmin(dists)
                    if dists[min_idx] < TRACKING_DIST_THR:
                        best_match = side_candidates[min_idx]
                
                if best_match is None:
                    best_match = sorted(side_candidates, key=lambda x: x['j3d'][0, 2])[0]

                # 平滑化
                current_j3d = best_match['j3d']
                if last_landmarks_3d[side] is not None:
                    smoothed_j3d = SMOOTHING_ALPHA * current_j3d + (1 - SMOOTHING_ALPHA) * last_landmarks_3d[side]
                else:
                    smoothed_j3d = current_j3d

                new_landmarks_3d[t, f_idx, side] = smoothed_j3d
                new_landmarks_2d[t, f_idx, side] = best_match['j2d']
                last_landmarks_3d[side] = smoothed_j3d

# ==========================================
# 4. 保存
# ==========================================
# ★変更: extrinsics を含めて保存
np.savez_compressed(SAVE_PATH, 
                    task_array=new_task_array, 
                    intrinsics=new_intrinsics,
                    extrinsics=new_extrinsics, 
                    landmarks_3d=new_landmarks_3d, 
                    landmarks_2d=new_landmarks_2d)
print(f"\n\n[DONE] Saved to {SAVE_PATH}")

#　床やテーブルを推定。まだ実装が終わっていない。ワールドのカメラにしたい。
# import numpy as np
# import cv2
# import torch
# import os
# from pathlib import Path
# from sklearn.linear_model import RANSACRegressor

# # --- モデル関連のインポート ---
# from depth_anything_3.api import DepthAnything3
# from hamer.models import load_hamer, DEFAULT_CHECKPOINT
# from hamer.utils import recursive_to
# from hamer.datasets.vitdet_dataset import ViTDetDataset
# from vitpose_model import ViTPoseModel
# from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
# from detectron2.config import LazyConfig
# # Panoptic用
# from detectron2 import model_zoo
# from detectron2.config import get_cfg
# from detectron2.engine import DefaultPredictor
# from detectron2.data import MetadataCatalog
# import hamer

# # ==========================================
# # 0. 設定 (Configuration)
# # ==========================================
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# PC_DATA_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/raw/pick_circle.npz"
# SAVE_PATH = "/mnt/e/Document/V2_DexHand-main (1)/SELEN/data/processed/pick_circle.npz"
# os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

# OUT_H, OUT_W = 280, 504 
# FINGER_WIDTH_M = 0.015 
# device = torch.device(DEVICE)

# # --- パラメータ調整 ---
# FRAME_STEP = 10          # 全フレーム処理 (精度優先)
# BATCH_SIZE = 10         
# SMOOTHING_ALPHA = 0.6   
# MAX_HAND_DEPTH = 2.5    
# TRACKING_DIST_THR = 0.5 

# # 床検出の対象クラス (COCO Panoptic)
# TARGET_FLOOR_CLASSES = [
#     "floor-wood", "floor-tile", "floor-stone", "floor-other", 
#     "rug", "carpet", "pavement", "road", "dining table"
# ]

# # ==========================================
# # 1. 関数: ワールド座標変換行列の計算 (床基準)
# # ==========================================# ==========================================
# # 1. 関数: ワールド座標変換 (既存のDetectorでテーブル検出版)
# # ==========================================
# def calculate_world_matrix(image_rgb, da_model, da_metric_model, detector):
#     print("--- Calculating World Alignment Matrix (Table Detection) ---")
    
#     # 1. 既存のdetector (ViTDet) で推論
#     im_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
#     outputs = detector(im_bgr)
    
#     instances = outputs["instances"]
#     # スコアが高いものだけ残す
#     valid_idx = instances.scores > 0.5
#     pred_classes = instances.pred_classes[valid_idx].cpu().numpy()
#     pred_masks = instances.pred_masks[valid_idx].cpu().numpy()
    
#     # クラス名を取得するためのメタデータ
#     # Detectron2のデフォルトCOCOカテゴリを使用
#     from detectron2.data import MetadataCatalog
#     # ViTDetが使っているデータセット名（通常は coco_2017_train などの形式だが、LazyConfigだと直接クラス名リストがない場合がある）
#     # ここでは一般的なCOCOのクラスID (60: dining table) を狙い撃ちするか、メタデータを探す
    
#     # 簡易的に COCOの "dining table" のIDを探す
#     # COCO Instance Segmentationにおいて dining table は通常 ID 60 ですが、
#     # モデルによって異なる場合があるため、MetadataCatalogから検索します。
#     # (LazyConfigの場合、メタデータが空の可能性があるため、COCO標準IDを仮定します)
    
#     # COCO dataset standard ID for 'dining table' is usually 60 in contiguous ID mapping used by Detectron2
#     # 確認: MetadataCatalog.get("coco_2017_val").thing_classes.index("dining table") -> 60
#     TARGET_CLASS_ID = 60 
    
#     floor_mask = np.zeros((image_rgb.shape[0], image_rgb.shape[1]), dtype=np.uint8)
#     found_target = False
    
#     # 検出された物体の中に「テーブル」があるか探す
#     for i, cls_id in enumerate(pred_classes):
#         # ID 60 (dining table) または それらしい大きな平面物体
#         if cls_id == TARGET_CLASS_ID:
#             print(f"  Found 'dining table' (ID: {cls_id})")
#             floor_mask = np.maximum(floor_mask, pred_masks[i].astype(np.uint8))
#             found_target = True
            
#     if not found_target:
#         print("  [WARNING] No table detected. Trying to use the largest object as reference...")
#         # テーブルが見つからない場合、一番面積が大きい物体（おそらく作業台）を基準にするという荒技
#         if len(pred_masks) > 0:
#             areas = np.sum(pred_masks, axis=(1, 2))
#             max_idx = np.argmax(areas)
#             floor_mask = pred_masks[max_idx].astype(np.uint8)
#             print(f"  Using largest object (ID: {pred_classes[max_idx]}) as reference plane.")
#             found_target = True
#         else:
#             print("  [ERROR] No objects detected to use as reference. Using Identity matrix.")
#             return np.eye(4, dtype=np.float32)

#     # 2. Depthを取得して3D点群化 (以下は前回と同じロジック)
#     with torch.no_grad():
#         preds_base = da_model.inference([image_rgb])
#         preds_metric = da_metric_model.inference([image_rgb])
#         depth = preds_metric.depth[0]
#         K = preds_base.intrinsics[0] if preds_base.intrinsics is not None else np.eye(3)

#     fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    
#     y_idxs, x_idxs = np.where(floor_mask > 0)
#     if len(y_idxs) < 100:
#         print("  [WARNING] Not enough points on the table. Using Identity matrix.")
#         return np.eye(4, dtype=np.float32)
    
#     step = max(1, len(y_idxs) // 2000)
#     y_idxs, x_idxs = y_idxs[::step], x_idxs[::step]
    
#     z_vals = depth[y_idxs, x_idxs]
#     x_vals = (x_idxs - cx) * z_vals / fx
#     y_vals = (y_idxs - cy) * z_vals / fy
#     points_3d = np.stack([x_vals, y_vals, z_vals], axis=1)

#     # 3. RANSACで平面推定
#     ransac = RANSACRegressor(residual_threshold=0.05)
#     ransac.fit(points_3d[:, :2], points_3d[:, 2])
#     a, b = ransac.estimator_.coef_
#     normal = np.array([a, b, -1.0])
#     normal = normal / np.linalg.norm(normal)
    
#     # 4. 回転行列 (Normal -> Up)
#     target_up = np.array([0, 1, 0])
#     v = np.cross(normal, target_up)
#     s = np.linalg.norm(v)
#     c = np.dot(normal, target_up)
#     if s < 1e-6:
#         R = np.eye(3) if c > 0 else -np.eye(3)
#     else:
#         vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
#         R = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))

#     # 5. 平行移動
#     centroid = np.mean(points_3d, axis=0)
#     rotated_centroid = R @ centroid
#     t = np.array([0, -rotated_centroid[1], 0])

#     T_cam_to_world = np.eye(4, dtype=np.float32)
#     T_cam_to_world[:3, :3] = R
#     T_cam_to_world[:3, 3] = t
    
#     print("  World Matrix calculated based on detected Table/Object.")
#     return T_cam_to_world.astype(np.float32)


# # ==========================================
# # 2. メイン処理開始
# # ==========================================
# print(f"--- Loading Models on {DEVICE} ---")
# da3_base = DepthAnything3.from_pretrained("depth-anything/da3-base").to(device).eval()
# da3_metric = DepthAnything3.from_pretrained("depth-anything/da3metric-large").to(device).eval()

# print(f"Loading raw data from {PC_DATA_PATH}...")
# data_load = np.load(PC_DATA_PATH)
# raw_video = data_load['video'][:, ::FRAME_STEP] 
# n_tasks, n_frames = raw_video.shape[0], raw_video.shape[1]
# H, W = OUT_H, OUT_W
# print(f"Total frames per task: {n_frames}")

# # ★最初のフレームでワールド行列を計算
# first_frame_raw = raw_video[0, 0]
# first_frame_rgb = cv2.resize(first_frame_raw, (OUT_W, OUT_H))

# # 他モデルロード
# hamer_model, hamer_cfg = load_hamer(DEFAULT_CHECKPOINT)
# hamer_model = hamer_model.to(device).eval()
# cpm = ViTPoseModel(device)

# det_cfg_path = Path(hamer.__file__).parent / 'configs' / 'cascade_mask_rcnn_vitdet_h_75ep.py'
# det_cfg = LazyConfig.load(str(det_cfg_path))
# det_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
# detector = DefaultPredictor_Lazy(det_cfg)
# WORLD_MATRIX = calculate_world_matrix(first_frame_rgb, da3_base, da3_metric, detector)

# # 保存用配列
# new_landmarks_3d = np.zeros((n_tasks, n_frames, 2, 21, 3), dtype=np.float32)
# new_landmarks_2d = np.zeros((n_tasks, n_frames, 2, 21, 2), dtype=np.float32)
# new_task_array = np.zeros((n_tasks, n_frames, 5, OUT_H, OUT_W), dtype=np.float32)
# new_intrinsics = np.zeros((n_tasks, n_frames, 3, 3), dtype=np.float32)
# new_extrinsics = np.zeros((n_tasks, n_frames, 4, 4), dtype=np.float32) # カメラ姿勢保存用

# # ==========================================
# # 3. 処理ループ
# # ==========================================
# for t in range(n_tasks):
#     last_landmarks_3d = {0: None, 1: None} 

#     for f_start in range(0, n_frames, BATCH_SIZE):
#         batch_frames_rgb = []
#         batch_indices = []
#         batch_frames_bgr = []

#         for i in range(BATCH_SIZE):
#             f_current = f_start + i
#             if f_current >= n_frames: break
            
#             frame_raw = raw_video[t, f_current]
#             frame_rgb = cv2.resize(frame_raw, (OUT_W, OUT_H))
#             frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            
#             batch_frames_rgb.append(frame_rgb)
#             batch_frames_bgr.append(frame_bgr)
#             batch_indices.append(f_current)

#         if not batch_frames_rgb: continue

#         print(f"\r>>> Processing Task {t}, Batch Frames {batch_indices[0]} - {batch_indices[-1]}...", end="")

#         with torch.no_grad():
#             preds_base_batch = da3_base.inference(batch_frames_rgb)
#             preds_metric_batch = da3_metric.inference(batch_frames_rgb)

#         for i, f_idx in enumerate(batch_indices):
#             frame_rgb = batch_frames_rgb[i]
#             frame_bgr = batch_frames_bgr[i]
#             full_depth_m = preds_metric_batch.depth[i]
            
#             if preds_base_batch.intrinsics is not None:
#                 K = preds_base_batch.intrinsics[i]
#             else:
#                 K = np.eye(3)
#             fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

#             # --- ★重要: カメラのワールド姿勢の計算 ---
#             # DepthAnythingが出す extrinsics (相対移動) を取得
#             rel_ext_4x4 = np.eye(4, dtype=np.float32)
#             if preds_base_batch.extrinsics is not None:
#                 ext = preds_base_batch.extrinsics[i]
#                 if ext.shape == (3, 4):
#                     rel_ext_4x4[:3, :4] = ext
#                 elif ext.shape == (4, 4):
#                     rel_ext_4x4 = ext
            
#             # カメラのワールド姿勢 = WorldMatrix(初期位置) × RelativeMotion(その後の動き)
#             # ※ DepthAnythingの出力仕様によっては逆の場合もあるが、一般的にカメラ移動は右から掛ける
#             camera_pose_world = WORLD_MATRIX @ rel_ext_4x4
#             new_extrinsics[t, f_idx] = camera_pose_world

#             # データ保存
#             rgb_norm = frame_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
#             depth_map = full_depth_m[np.newaxis].astype(np.float32)
#             conf_map = cv2.resize(preds_metric_batch.conf[i], (OUT_W, OUT_H))[np.newaxis] if preds_metric_batch.conf is not None else np.ones((1, OUT_H, OUT_W), dtype=np.float32)
#             new_task_array[t, f_idx] = np.concatenate([rgb_norm, depth_map, conf_map], axis=0)
#             new_intrinsics[t, f_idx] = K

#             # ハンド検出
#             det_out = detector(frame_bgr)
#             instances = det_out['instances']
#             valid_idx = (instances.pred_classes == 0) & (instances.scores > 0.5)
#             if not valid_idx.any(): continue

#             pred_bboxes = instances.pred_boxes.tensor[valid_idx].cpu().numpy()
#             pred_masks = instances.pred_masks[valid_idx].cpu().numpy()
#             pred_scores = instances.scores[valid_idx].cpu().numpy()

#             real_hand_indices = []
#             for m_i, mask in enumerate(pred_masks):
#                 median_depth = np.median(full_depth_m[mask])
#                 if 0.1 < median_depth < MAX_HAND_DEPTH:
#                     real_hand_indices.append(m_i)
#             if not real_hand_indices: continue

#             vit_in_bboxes = [np.concatenate([pred_bboxes[ri:ri+1], pred_scores[ri:ri+1, None]], axis=1) for ri in real_hand_indices]
#             vit_out = cpm.predict_pose(frame_rgb, vit_in_bboxes)

#             bboxes_list, sides_list, masks_list = [], [], []
#             frame_candidates = []

#             for v_i, p in enumerate(vit_out):
#                 orig_idx = real_hand_indices[v_i]
#                 for side, keyp in [(0, p['keypoints'][-42:-21]), (1, p['keypoints'][-21:])]:
#                     valid = keyp[:,2] > 0.6
#                     if np.sum(valid) > 3:
#                         bboxes_list.append([keyp[:,0].min(), keyp[:,1].min(), keyp[:,0].max(), keyp[:,1].max()])
#                         sides_list.append(side)
#                         masks_list.append(pred_masks[orig_idx])

#             if not bboxes_list: continue

#             dataset = ViTDetDataset(hamer_cfg, frame_bgr, np.array(bboxes_list), np.array(sides_list), rescale_factor=2.0)
#             loader = torch.utils.data.DataLoader(dataset, batch_size=len(bboxes_list))

#             for batch in loader:
#                 batch = recursive_to(batch, device)
#                 with torch.no_grad():
#                     out = hamer_model(batch)
                
#                 joints_3d_rel_raw = out['pred_keypoints_3d'].cpu().numpy()
#                 joints_2d_norm = out['pred_keypoints_2d'].cpu().numpy()

#                 for h_idx in range(len(bboxes_list)):
#                     side = sides_list[h_idx]
#                     box_c, box_s = batch["box_center"][h_idx].cpu().numpy(), batch["box_size"][h_idx].cpu().numpy()
#                     hand_mask = masks_list[h_idx]

#                     u_px = joints_2d_norm[h_idx, :, 0] * box_s + box_c[0]
#                     v_px = joints_2d_norm[h_idx, :, 1] * box_s + box_c[1]

#                     rel_j3d = joints_3d_rel_raw[h_idx].copy()
#                     rel_j3d -= rel_j3d[0] 

#                     valid_tgt_indices = []
#                     for k in range(21):
#                         ui, vi = int(np.clip(u_px[k], 0, W-1)), int(np.clip(v_px[k], 0, H-1))
#                         if hand_mask[vi, ui] == 0 or full_depth_m[vi, ui] <= 0: continue
#                         dynamic_threshold = (FINGER_WIDTH_M * fx) / full_depth_m[vi, ui]
#                         is_occluded = False
#                         for other_idx in valid_tgt_indices:
#                             dist_2d = np.linalg.norm([u_px[k] - u_px[other_idx], v_px[k] - v_px[other_idx]])
#                             if dist_2d < dynamic_threshold:
#                                 if rel_j3d[k, 2] > rel_j3d[other_idx, 2]: is_occluded = True; break
#                                 elif rel_j3d[other_idx, 2] > rel_j3d[k, 2]: valid_tgt_indices.remove(other_idx); break
#                         if not is_occluded: valid_tgt_indices.append(k)

#                     full_tgt_pts = {k: np.array([(u_px[k]-cx)*full_depth_m[int(v_px[k]), int(u_px[k])]/fx, 
#                                                 (v_px[k]-cy)*full_depth_m[int(v_px[k]), int(u_px[k])]/fy, 
#                                                 full_depth_m[int(v_px[k]), int(u_px[k])]]) for k in valid_tgt_indices}

#                     HAND_EDGES = [(0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8), (0,9), (9,10), (10,11), (11,12), (0,13), (13,14), (14,15), (15,16), (0,17), (17,18), (18,19), (19,20)]
#                     src_bones, tgt_bones = [], []
#                     for i1, i2 in HAND_EDGES:
#                         if i1 in full_tgt_pts and i2 in full_tgt_pts:
#                             tgt_bones.append(np.linalg.norm(full_tgt_pts[i1] - full_tgt_pts[i2]))
#                             src_bones.append(np.linalg.norm(rel_j3d[i1] - rel_j3d[i2]))
                    
#                     s_opt = np.clip(np.mean(tgt_bones)/np.mean(src_bones), 1.0, 1.4) if src_bones else 1.1

#                     if len(full_tgt_pts) >= 3:
#                         A, B = np.array([rel_j3d[k] for k in full_tgt_pts.keys()]), np.array([full_tgt_pts[k] for k in full_tgt_pts.keys()])
#                         centroid_A, centroid_B = np.mean(A, axis=0), np.mean(B, axis=0)
#                         H_mat = (A - centroid_A).T @ (B - centroid_B)
#                         U, S, Vt = np.linalg.svd(H_mat)
#                         R = Vt.T @ U.T
#                         if np.linalg.det(R) < 0: Vt[2, :] *= -1; R = Vt.T @ U.T
#                         final_j3d = s_opt * (R @ (rel_j3d - centroid_A).T).T + centroid_B
#                     else:
#                         z_wrist = full_depth_m[int(v_px[0]), int(u_px[0])] if full_depth_m[int(v_px[0]), int(u_px[0])] > 0 else np.median(full_depth_m[hand_mask > 0])
#                         final_j3d = rel_j3d * s_opt + np.array([(u_px[0]-cx)*z_wrist/fx, (v_px[0]-cy)*z_wrist/fy, z_wrist])

#                     # レイ吸着
#                     for k in range(21):
#                         zi = final_j3d[k, 2]
#                         final_j3d[k, 0], final_j3d[k, 1] = (u_px[k]-cx)*zi/fx, (v_px[k]-cy)*zi/fy

#                     # ★重要: 手の座標をワールド座標へ変換
#                     # Camera Coordinates -> World Coordinates
#                     # points (21, 3) -> homogeneous (21, 4) -> multiply -> back to (21, 3)
#                     ones = np.ones((21, 1))
#                     pts_homo = np.hstack([final_j3d, ones]) # (21, 4)
                    
#                     # 現在のフレームのカメラ位置(camera_pose_world)を使って変換
#                     # camera_pose_world は Cam -> World の行列なので、
#                     # Local座標(Cam) にこれを掛ければ World座標になる
#                     pts_world = (camera_pose_world @ pts_homo.T).T 
#                     final_j3d_world = pts_world[:, :3]

#                     frame_candidates.append({'side': side, 'j3d': final_j3d_world, 'j2d': np.stack([u_px, v_px], axis=-1)})

#             # --- トラッキング (ワールド座標で行う) ---
#             for side in [0, 1]:
#                 side_candidates = [c for c in frame_candidates if c['side'] == side]
#                 if not side_candidates: continue
#                 best_match = None
#                 if last_landmarks_3d[side] is not None:
#                     dists = [np.linalg.norm(c['j3d'][0] - last_landmarks_3d[side][0]) for c in side_candidates]
#                     min_idx = np.argmin(dists)
#                     if dists[min_idx] < TRACKING_DIST_THR: best_match = side_candidates[min_idx]
#                 if best_match is None: best_match = sorted(side_candidates, key=lambda x: x['j3d'][0, 2])[0]

#                 # 平滑化
#                 current_j3d = best_match['j3d']
#                 if last_landmarks_3d[side] is not None:
#                     smoothed_j3d = SMOOTHING_ALPHA * current_j3d + (1 - SMOOTHING_ALPHA) * last_landmarks_3d[side]
#                 else:
#                     smoothed_j3d = current_j3d

#                 new_landmarks_3d[t, f_idx, side] = smoothed_j3d
#                 new_landmarks_2d[t, f_idx, side] = best_match['j2d']
#                 last_landmarks_3d[side] = smoothed_j3d

# # ==========================================
# # 4. 保存
# # ==========================================
# np.savez_compressed(SAVE_PATH, 
#                     task_array=new_task_array, 
#                     intrinsics=new_intrinsics,
#                     extrinsics=new_extrinsics,  # ★ワールド基準のカメラ姿勢
#                     world_matrix=WORLD_MATRIX,  # ★基準となった初期変換行列
#                     landmarks_3d=new_landmarks_3d, 
#                     landmarks_2d=new_landmarks_2d)
# print(f"\n\n[DONE] Saved to {SAVE_PATH}")