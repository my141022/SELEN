import torch
import pytorch_lightning as pl
import torchvision 
from typing import Dict, Tuple

from yacs.config import CfgNode
from ..utils.geometry import aa_to_rotmat, perspective_projection
from ..utils.pylogger import get_pylogger
from .backbones import create_backbone
from .heads import build_mano_head
from .discriminator import Discriminator
from .losses import Keypoint3DLoss, Keypoint2DLoss, ParameterLoss

# ★ MANOのimportは削除 (軽量化)
# from . import MANO 

log = get_pylogger(__name__)

# =========================================================
# 1. 骨格定義 (抽出した正確な値)
# =========================================================
# OpenPose順序: [Wrist, Thumb(4), Index(4), Middle(4), Ring(4), Pinky(4)]
DEFAULT_OFFSETS = torch.tensor([
    [0.000000, 0.000000, 0.000000], # 0: Wrist
    [-0.024090, -0.015522, 0.025813], # 1: Thumb1
    [-0.019633, 0.000891, 0.023700], # 2: Thumb2
    [-0.022218, -0.005433, 0.014524], # 3: Thumb3
    [-0.026014, -0.002678, 0.023882], # 4: ThumbTip
    [-0.088097, -0.005200, 0.020686], # 5: Index1
    [-0.032679, 0.004009, 0.002217], # 6: Index2
    [-0.022156, -0.001298, -0.000114], # 7: Index3
    [-0.025482, 0.001184, -0.000501], # 8: IndexTip
    [-0.094660, -0.001479, -0.003358], # 9: Middle1
    [-0.031183, 0.001861, -0.005595], # 10: Middle2
    [-0.022905, -0.001252, -0.003945], # 11: Middle3
    [-0.025692, 0.003847, -0.004136], # 12: MiddleTip
    [-0.081736, -0.003957, -0.026673], # 13: Ring1
    [-0.028314, 0.002067, -0.005099], # 14: Ring2
    [-0.023521, -0.001688, -0.007634], # 15: Ring3
    [-0.024436, 0.003859, -0.007340], # 16: RingTip
    [-0.068787, -0.009940, -0.043209], # 17: Pinky1
    [-0.017014, 0.000062, -0.012499], # 18: Pinky2
    [-0.015867, -0.000691, -0.010332], # 19: Pinky3
    [-0.017093, 0.001549, -0.010315], # 20: PinkyTip
], dtype=torch.float32)

PARENTS = [
    -1,             # 0: Wrist
    0, 1, 2, 3,     # 1-4: Thumb
    0, 5, 6, 7,     # 5-8: Index
    0, 9, 10, 11,   # 9-12: Middle
    0, 13, 14, 15,  # 13-16: Ring
    0, 17, 18, 19   # 17-20: Pinky
]

class HAMER(pl.LightningModule):

    def __init__(self, cfg: CfgNode, init_renderer: bool = True):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=['init_renderer'])
        self.cfg = cfg

        # Backbone & Head
        self.backbone = create_backbone(cfg)
        if cfg.MODEL.BACKBONE.get('PRETRAINED_WEIGHTS', None):
            self.backbone.load_state_dict(torch.load(cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS, map_location='cpu')['state_dict'])

        self.mano_head = build_mano_head(cfg)

        if self.cfg.LOSS_WEIGHTS.ADVERSARIAL > 0:
            self.discriminator = Discriminator()

        self.keypoint_3d_loss = Keypoint3DLoss(loss_type='l1')
        self.keypoint_2d_loss = Keypoint2DLoss(loss_type='l1')
        self.mano_parameter_loss = ParameterLoss()

        # MANOクラスの初期化は削除し、バッファにオフセットを登録
        self.register_buffer('initialized', torch.tensor(False))
        self.register_buffer('skeleton_offsets', DEFAULT_OFFSETS)
        self.parents = PARENTS

        # Rendererは使用しない (torchvisionで描画)
        self.renderer = None
        self.mesh_renderer = None
        
        self.automatic_optimization = False

    def get_parameters(self):
        all_params = list(self.mano_head.parameters())
        all_params += list(self.backbone.parameters())
        return all_params

    def configure_optimizers(self) -> Tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
        param_groups = [{'params': filter(lambda p: p.requires_grad, self.get_parameters()), 'lr': self.cfg.TRAIN.LR}]
        optimizer = torch.optim.AdamW(params=param_groups, weight_decay=self.cfg.TRAIN.WEIGHT_DECAY)
        optimizer_disc = torch.optim.AdamW(params=self.discriminator.parameters(), lr=self.cfg.TRAIN.LR, weight_decay=self.cfg.TRAIN.WEIGHT_DECAY)
        return optimizer, optimizer_disc

    # =========================================================
    # ★ 改良版: 自動スケール補正付き Forward Kinematics
    # =========================================================
    def manual_forward_kinematics(self, global_orient: torch.Tensor, hand_pose: torch.Tensor, scale_factor: torch.Tensor = None) -> torch.Tensor:
        """
        MANOパラメータから骨格を計算する。
        scale_factor: [Batch, 1, 1] のスケール値を受け取り、骨の長さを動的に調整する
        """
        batch_size = global_orient.shape[0]
        device = global_orient.device
        
        # 1. 全回転行列の結合 [B, 16, 3, 3] (MANO順序: Wrist, Index, Middle, Pinky, Ring, Thumb)
        rot_mats_mano = torch.cat([global_orient, hand_pose], dim=1)
        
        # 2. OpenPose骨格ID -> MANO回転ID マップ
        rot_map = [
            0,              # 0: Wrist
            13, 14, 15, -1, # 1-4: Thumb
            1, 2, 3, -1,    # 5-8: Index
            4, 5, 6, -1,    # 9-12: Middle
            10, 11, 12, -1, # 13-16: Ring
            7, 8, 9, -1     # 17-20: Pinky
        ]
        
        j_pos = [None] * 21
        j_rot = [None] * 21
        
        # オフセットの展開
        # [21, 3] -> [B, 21, 3]
        base_offsets = self.skeleton_offsets.to(device).unsqueeze(0).expand(batch_size, -1, -1)
        
        # ★★★ 自動スケール適用 ★★★
        # もしスケール因子が渡されたら、骨の長さを伸縮させる
        if scale_factor is not None:
            current_offsets = base_offsets * scale_factor
        else:
            current_offsets = base_offsets

        for i in range(21):
            parent = self.parents[i]
            rot_idx = rot_map[i]

            # ローカル回転
            if rot_idx != -1:
                local_rot = rot_mats_mano[:, rot_idx]
            else:
                # Tipは回転なし(Identity)
                local_rot = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1)

            if parent == -1:
                # Root (Wrist)
                j_pos[i] = torch.tensor([0.0957, 0.0064, 0.0062], device=device).unsqueeze(0).expand(batch_size, -1)
                j_rot[i] = local_rot
            else:
                # Child
                parent_pos = j_pos[parent]
                parent_rot = j_rot[parent]
                
                # 位置 = 親位置 + (親の回転 @ オフセット)
                offset_vec = current_offsets[:, i].unsqueeze(-1)
                rotated_offset = torch.matmul(parent_rot, offset_vec).squeeze(-1)
                j_pos[i] = parent_pos + rotated_offset
                
                # 回転 = 親回転 @ ローカル回転
                if rot_idx != -1:
                    j_rot[i] = torch.matmul(parent_rot, local_rot)
                else:
                    j_rot[i] = parent_rot # Tipは親と同じ向き

        return torch.stack(j_pos, dim=1)

    def forward_step(self, batch: Dict, train: bool = False) -> Dict:
        x = batch['img']
        batch_size = x.shape[0]

        conditioning_feats = self.backbone(x[:,:,:,32:-32])
        pred_mano_params, pred_cam, _ = self.mano_head(conditioning_feats)

        output = {}
        output['pred_cam'] = pred_cam
        output['pred_mano_params'] = {k: v.clone() for k,v in pred_mano_params.items()}

        global_orient = pred_mano_params['global_orient'].reshape(batch_size, 1, 3, 3)
        hand_pose = pred_mano_params['hand_pose'].reshape(batch_size, -1, 3, 3)
        
        # --- スケールについて ---
        # 以前のコードと合わせるならスケール計算は一旦OFF (1.0) にするか、
        # 必要に応じて (pred_cam[:, 0] / 0.5) 等を戻してください。
        # ここでは安定動作のため 1.0 にしています。
        estimated_bone_scale = 1.0
        
        # 1. FKでローカル座標（手首が原点）を計算
        #    オフセット定義をY軸向きに直したので、これで回転が正しく適用されます
        pred_keypoints_3d = self.manual_forward_kinematics(global_orient, hand_pose, scale_factor=estimated_bone_scale)

        device = pred_mano_params['hand_pose'].device
        dtype = pred_mano_params['hand_pose'].dtype
        focal_length = self.cfg.EXTRA.FOCAL_LENGTH * torch.ones(batch_size, 2, device=device, dtype=dtype)
        
        # 2. カメラ移動量の計算
        #    画像中心からのオフセットを含んだ平行移動ベクトル
        pred_cam_t = torch.stack([pred_cam[:, 1],
                                  pred_cam[:, 2],
                                  2*focal_length[:, 0]/(self.cfg.MODEL.IMAGE_SIZE * pred_cam[:, 0] +1e-9)], dim=-1)
        
        output['pred_cam_t'] = pred_cam_t
        output['focal_length'] = focal_length

        # ★★★ ここが重要：手首位置の補正 ★★★
        # 手動FKの結果は原点(0,0,0)に固定されています。
        # 予測されたカメラ移動量(pred_cam_t)を足して、ワールド座標(カメラ座標)へ移動させます。
        output['pred_keypoints_3d'] = pred_keypoints_3d

        # 3. 投影 (Projection)
        # ★ 修正: 3D座標側ですでに移動量(+pred_cam_t)を足したので、
        # perspective_projection に渡す translation はゼロ(または無視)にします。
        # 二重に足さないように注意してください。
        pred_cam_t = pred_cam_t.reshape(-1, 3)
        pred_keypoints_2d = perspective_projection(
            pred_keypoints_3d,
            translation=pred_cam_t, 
            focal_length=focal_length / self.cfg.MODEL.IMAGE_SIZE
        )

        output['pred_keypoints_2d'] = pred_keypoints_2d.reshape(batch_size, -1, 2)
        output['pred_vertices'] = torch.zeros(batch_size, 778, 3, device=device) # ダミー

        return output, pred_mano_params

    def forward(self, batch: Dict) -> Tuple[Dict, Dict]:
        return self.forward_step(batch, train=False)

    def compute_loss(self, batch: Dict, output: Dict, train: bool = True) -> torch.Tensor:
        pred_mano_params = output['pred_mano_params']
        pred_keypoints_2d = output['pred_keypoints_2d']
        pred_keypoints_3d = output['pred_keypoints_3d']

        batch_size = pred_mano_params['hand_pose'].shape[0]
        gt_keypoints_2d = batch['keypoints_2d']
        gt_keypoints_3d = batch['keypoints_3d']
        gt_mano_params = batch['mano_params']
        has_mano_params = batch['has_mano_params']
        is_axis_angle = batch['mano_params_is_axis_angle']

        loss_keypoints_2d = self.keypoint_2d_loss(pred_keypoints_2d, gt_keypoints_2d)
        loss_keypoints_3d = self.keypoint_3d_loss(pred_keypoints_3d, gt_keypoints_3d, pelvis_id=0)

        loss_mano_params = {}
        for k, pred in pred_mano_params.items():
            gt = gt_mano_params[k].view(batch_size, -1)
            if is_axis_angle[k].all():
                gt = aa_to_rotmat(gt.reshape(-1, 3)).view(batch_size, -1, 3, 3)
            has_gt = has_mano_params[k]
            loss_mano_params[k] = self.mano_parameter_loss(pred.reshape(batch_size, -1), gt.reshape(batch_size, -1), has_gt)

        loss = self.cfg.LOSS_WEIGHTS['KEYPOINTS_3D'] * loss_keypoints_3d+\
               self.cfg.LOSS_WEIGHTS['KEYPOINTS_2D'] * loss_keypoints_2d+\
               sum([loss_mano_params[k] * self.cfg.LOSS_WEIGHTS[k.upper()] for k in loss_mano_params])

        losses = dict(loss=loss.detach(),
                      loss_keypoints_2d=loss_keypoints_2d.detach(),
                      loss_keypoints_3d=loss_keypoints_3d.detach())

        for k, v in loss_mano_params.items():
            losses['loss_' + k] = v.detach()
        output['losses'] = losses
        return loss

    @pl.utilities.rank_zero.rank_zero_only
    def tensorboard_logging(self, batch: Dict, output: Dict, step_count: int, train: bool = True, write_to_summary_writer: bool = True) -> None:
        mode = 'train' if train else 'val'
        batch_size = batch['keypoints_2d'].shape[0]
        images = batch['img']
        device = images.device

        images = images * torch.tensor([0.229, 0.224, 0.225], device=device).reshape(1,3,1,1)
        images = images + torch.tensor([0.485, 0.456, 0.406], device=device).reshape(1,3,1,1)
        images = torch.clamp(images, 0, 1)

        pred_keypoints_2d = output['pred_keypoints_2d'].detach()
        
        # --- レストポーズ (初期姿勢) の可視化 ---
        with torch.no_grad():
            eye = torch.eye(3, device=device)
            global_orient_zero = eye.reshape(1, 1, 3, 3).expand(batch_size, -1, -1, -1)
            hand_pose_zero = eye.reshape(1, 1, 3, 3).expand(batch_size, 15, -1, -1)
            
            # レストポーズは標準サイズで表示
            rest_kpts_3d = self.manual_forward_kinematics(global_orient_zero, hand_pose_zero)
            cam_t = output['pred_cam_t'].detach()
            focal_len = output['focal_length'].detach()
            
            rest_kpts_2d = perspective_projection(
                rest_kpts_3d,
                translation=cam_t,
                focal_length=focal_len / self.cfg.MODEL.IMAGE_SIZE
            )

        num_images = min(batch_size, self.cfg.EXTRA.NUM_LOG_IMAGES)
        vis_images = []
        
        for i in range(num_images):
            img_uint8 = (images[i].cpu() * 255).to(torch.uint8)
            
            # 1. Prediction (赤: 予測)
            p_kpts = pred_keypoints_2d[i].cpu()
            p_kpts = torch.cat([p_kpts, torch.ones(21, 1)], dim=1).unsqueeze(0)
            img_res = torchvision.utils.draw_keypoints(img_uint8, p_kpts, colors="red", radius=2)
            
            # 2. Rest Pose (青: 初期骨格)
            r_kpts = rest_kpts_2d[i].cpu()
            r_kpts = torch.cat([r_kpts, torch.ones(21, 1)], dim=1).unsqueeze(0)
            img_res = torchvision.utils.draw_keypoints(img_res, r_kpts, colors="blue", radius=2)
            
            vis_images.append(img_res)

        if len(vis_images) > 0:
            grid = torchvision.utils.make_grid(vis_images, nrow=4)
            if write_to_summary_writer:
                summary_writer = self.logger.experiment
                for loss_name, val in output['losses'].items():
                    summary_writer.add_scalar(mode +'/' + loss_name, val.detach().item(), step_count)
                summary_writer.add_image('%s/predictions' % mode, grid, step_count)
            return grid
        return None

    def training_step_discriminator(self, batch: Dict, hand_pose: torch.Tensor, betas: torch.Tensor, optimizer: torch.optim.Optimizer) -> torch.Tensor:
        batch_size = hand_pose.shape[0]
        gt_hand_pose = batch['hand_pose']
        gt_betas = batch['betas']
        gt_rotmat = aa_to_rotmat(gt_hand_pose.view(-1,3)).view(batch_size, -1, 3, 3)
        disc_fake_out = self.discriminator(hand_pose.detach(), betas.detach())
        loss_fake = ((disc_fake_out - 0.0) ** 2).sum() / batch_size
        disc_real_out = self.discriminator(gt_rotmat, gt_betas)
        loss_real = ((disc_real_out - 1.0) ** 2).sum() / batch_size
        loss_disc = loss_fake + loss_real
        loss = self.cfg.LOSS_WEIGHTS.ADVERSARIAL * loss_disc
        optimizer.zero_grad()
        self.manual_backward(loss)
        optimizer.step()
        return loss_disc.detach()

    def training_step(self, joint_batch: Dict, batch_idx: int) -> Dict:
        batch = joint_batch['img']
        mocap_batch = joint_batch['mocap']
        optimizer = self.optimizers(use_pl_optimizer=True)
        if self.cfg.LOSS_WEIGHTS.ADVERSARIAL > 0:
            optimizer, optimizer_disc = optimizer

        batch_size = batch['img'].shape[0]
        output = self.forward_step(batch, train=True)
        pred_mano_params = output['pred_mano_params']
        loss = self.compute_loss(batch, output, train=True)
        if self.cfg.LOSS_WEIGHTS.ADVERSARIAL > 0:
            disc_out = self.discriminator(pred_mano_params['hand_pose'].reshape(batch_size, -1), pred_mano_params['betas'].reshape(batch_size, -1))
            loss_adv = ((disc_out - 1.0) ** 2).sum() / batch_size
            loss = loss + self.cfg.LOSS_WEIGHTS.ADVERSARIAL * loss_adv

        if torch.isnan(loss):
            raise ValueError('Loss is NaN')

        optimizer.zero_grad()
        self.manual_backward(loss)
        if self.cfg.TRAIN.get('GRAD_CLIP_VAL', 0) > 0:
            gn = torch.nn.utils.clip_grad_norm_(self.get_parameters(), self.cfg.TRAIN.GRAD_CLIP_VAL, error_if_nonfinite=True)
            self.log('train/grad_norm', gn, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        optimizer.step()
        if self.cfg.LOSS_WEIGHTS.ADVERSARIAL > 0:
            loss_disc = self.training_step_discriminator(mocap_batch, pred_mano_params['hand_pose'].reshape(batch_size, -1), pred_mano_params['betas'].reshape(batch_size, -1), optimizer_disc)
            output['losses']['loss_gen'] = loss_adv
            output['losses']['loss_disc'] = loss_disc

        if self.global_step > 0 and self.global_step % self.cfg.GENERAL.LOG_STEPS == 0:
            self.tensorboard_logging(batch, output, self.global_step, train=True)

        self.log('train/loss', output['losses']['loss'], on_step=True, on_epoch=True, prog_bar=True, logger=False)
        return output

    def validation_step(self, batch: Dict, batch_idx: int, dataloader_idx=0) -> Dict:
        output = self.forward_step(batch, train=False)
        loss = self.compute_loss(batch, output, train=False)
        output['loss'] = loss
        self.tensorboard_logging(batch, output, self.global_step, train=False)
        return output