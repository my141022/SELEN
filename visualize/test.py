import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# あなたのログに出力されたテンソルデータ
pred_keypoints_3d = torch.tensor([[ 0.0957,  0.0064,  0.0062],
         [ 0.0716, -0.0091,  0.0320],
         [ 0.0519, -0.0082,  0.0557],
         [ 0.0297, -0.0137,  0.0702],
         [ 0.0037, -0.0164,  0.0941],
         [ 0.0076,  0.0012,  0.0269],
         [-0.0251,  0.0052,  0.0291],
         [-0.0473,  0.0039,  0.0290],
         [-0.0727,  0.0051,  0.0285],
         [ 0.0010,  0.0049,  0.0028],
         [-0.0302,  0.0068, -0.0028],
         [-0.0531,  0.0055, -0.0067],
         [-0.0788,  0.0094, -0.0108],
         [ 0.0139,  0.0024, -0.0205],
         [-0.0144,  0.0045, -0.0256],
         [-0.0379,  0.0028, -0.0332],
         [-0.0623,  0.0067, -0.0406],
         [ 0.0269, -0.0036, -0.0370],
         [ 0.0099, -0.0035, -0.0495],
         [-0.0060, -0.0042, -0.0599],
         [-0.0231, -0.0026, -0.0702]])

def visualize_hand(kpts):
    # バッチ次元がある場合は削除
    if kpts.dim() == 3:
        kpts = kpts[0]
    
    kpts = kpts.cpu().numpy()
    
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # OpenPose順序での接続定義
    # 0:Wrist
    # 1-4: Thumb, 5-8: Index, 9-12: Middle, 13-16: Ring, 17-20: Pinky
    bones = [
        # Thumb
        (0, 1), (1, 2), (2, 3), (3, 4),
        # Index
        (0, 5), (5, 6), (6, 7), (7, 8),
        # Middle
        (0, 9), (9, 10), (10, 11), (11, 12),
        # Ring
        (0, 13), (13, 14), (14, 15), (15, 16),
        # Pinky
        (0, 17), (17, 18), (18, 19), (19, 20)
    ]
    
    # 点を描画
    ax.scatter(kpts[:, 0], kpts[:, 1], kpts[:, 2], c='red', marker='o')
    
    # 骨を描画
    for s, e in bones:
        ax.plot([kpts[s, 0], kpts[e, 0]], 
                [kpts[s, 1], kpts[e, 1]], 
                [kpts[s, 2], kpts[e, 2]], c='blue')
        
    # ラベルと軸調整
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # スケールを揃える（形が歪まないように）
    limit = 0.15 # 15cm
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    
    # 視点調整
    ax.view_init(elev=-90, azim=-90) # 手のひらを正面に向けやすい角度
    
    plt.show()

if __name__ == "__main__":
    visualize_hand(pred_keypoints_3d)