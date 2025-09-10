import os
import random
import numpy as np
import mmcv
from pyquaternion import Quaternion
from torch.utils.data import Dataset
from mmdet3d.datasets.pipelines import Compose
from mmdet3d.core import LiDARInstance3DBoxes
from .builder import DATASETS
import copy
from mmcv.parallel import DataContainer as DC
import torch

@DATASETS.register_module()
class MoraiDataset(Dataset):
    """
    nuScenes VAD 파이프라인과 동일한 __getitem__/prepare_* 인터페이스를 제공하는 MORAI용 Dataset.
    - ann_file: morai_make_infos.py가 만든 PKL(list[dict])
    - data_infos[i] (= info) 안에는 다음 키들이 포함되어 있어야 함:
        token, scene_token, frame_idx, timestamp,
        sweeps, cams{CAMERA_1..5: data_path, cam_intrinsic, sensor2ego_rotation, sensor2ego_translation (선택: sensor2lidar_*)},
        lidar2ego_rotation, lidar2ego_translation, ego2global_rotation, ego2global_translation,
        can_bus(18), map_location, fut_valid_flag,
        gt_* (agents), gt_ego_* (ego)
    """

    def __init__(self,
                 data_root,
                 pipeline,
                 bev_size,
                 pc_range,
                 queue_length,
                 test_mode=True,
                 **kwargs):
        self.data_root = data_root
        self.test_mode = test_mode
        self.queue_length = int(queue_length)
        self.pipeline = Compose(pipeline)
        self.bev_size = bev_size
        self.pc_range = pc_range

        # class/속성 플래그
        self.CLASSES = kwargs.get('classes', None)
        self.with_velocity = kwargs.get('with_velocity', True)
        self.with_attr = kwargs.get('with_attr', True)
        self.use_valid_flag = True
        self.filter_empty_gt = False  # map 벡터 없을 때 비우지 않도록
        # self.vector_map = VectorizedLocalMap(self.data_root, 
        #                     patch_size=self.patch_size, map_classes=self.MAPCLASSES, 
        #                     fixed_ptsnum_per_line=map_fixed_ptsnum_per_line,
        #                     padding_value=self.padding_value)
        # VAD 스타일: data_infos 사용 (기존 self.infos → self.data_infos로 정리)
        ann_file = kwargs.get('ann_file')
        assert ann_file is not None, 'ann_file is required'
        self.data_infos = mmcv.load(ann_file)

        # 그룹 플래그(단일 스케일)
        self.flag = np.zeros(len(self), dtype=np.uint8)
        self.interval = kwargs.get('interval', 10)
        # 씬/프레임 → 인덱스 캐시
        self._scene_frame_to_idx = {}
        self._scene_sorted_frames = {}
        for i, inf in enumerate(self.data_infos):
            folder_name = inf['scene_token']
            fr = int(inf['frame_idx'])
            self._scene_frame_to_idx.setdefault(folder_name, {})[fr] = i
        for folder_name, d in self._scene_frame_to_idx.items():
            self._scene_sorted_frames[folder_name] = sorted(d.keys())

    # -------------------- 길이/랜덤 대체 --------------------
    def __len__(self):
        return len(self.data_infos)

    def _rand_another(self, idx):
        pool = len(self)
        return random.randint(0, pool - 1) if pool > 1 else idx

    # -------------------- nuScenes VAD 호환 __getitem__ --------------------
    def __getitem__(self, index):
        if self.test_mode:
            return self.prepare_test_data(index)
        # nuScenes VAD 패턴: prepare_train_data가 None이면 다른 인덱스로 재시도
        while True:
            data = self.prepare_train_data(index)
            if data is None:
                index = self._rand_another(index)
                continue
            return data

    # -------------------- 큐 빌드 + 파이프라인 --------------------
    def prepare_train_data(self, index):
        """큐 길이 Q = queue_length. 시간 축 규약:
           -2: 현재, -1: 미래, :-2: 과거(필요시 중간 포함)
           VAD의 union2one으로 (Q, ·) 텐서 스택을 만든다."""
        anchor = self.data_infos[index]
        folder_name = anchor['scene_token']
        cur_frame = int(anchor['frame_idx'])

        # 씬 프레임 리스트
        frames = self._scene_sorted_frames[folder_name]
        # 현재 프레임 위치
        cur_pos = frames.index(cur_frame)

        # Q = prev_count + 2 (현재/미래)
        Q = self.queue_length
        assert Q >= 2, 'queue_length must be >= 2'
        prev_need = Q - 2

        # 과거 프레임들(가능한 만큼)
        prev_frames = frames[max(0, cur_pos - prev_need):cur_pos]
        # 부족하면 앞쪽 프레임으로 패딩(맨 앞 프레임 반복)
        while len(prev_frames) < prev_need:
            prev_frames = [frames[0]] + prev_frames

        # 현재/미래 프레임
        fut_frame = frames[min(cur_pos + 1, len(frames) - 1)]

        # 시간 큐(과거..., 현재, 미래)
        frame_queue = prev_frames + [cur_frame, fut_frame]
        assert len(frame_queue) == Q

        queue = []
        for f in frame_queue:
            input_dict, info = self._get_info_by_scene_frame(folder_name, f)
            input_dict = self.get_data_info_by_info(info, input_dict)

            # ann_info는 anchor(현재 프레임 = 큐에서 -2 위치)에서만 사용
            # if f == cur_frame:
            #     ann_info = self.get_ann_info(index, info)
            #     input_dict.update(ann_info=ann_info)

            # pre_pipeline(meta 키 셋업)
            self.pre_pipeline(input_dict)

            # 이미지/점 파이프라인 실행
            example = self.pipeline(input_dict)
            if example is None:
                return None

            # (선택) 벡터맵 파이프라인: 맵 쓸 거면 구현/활성화
            example = self.vectormap_pipeline(example, input_dict)

            queue.append(example)

        # 큐를 하나로 병합(각 키를 시간 차원으로 스택)
        return self.union2one(queue)

    def prepare_test_data(self, index):
        info = self.data_infos[index]
        input_dict = self.get_data_info_by_info(info)
        self.pre_pipeline(input_dict)
        example = self.pipeline(input_dict)
        example = self.vectormap_pipeline(example, input_dict)
        return example

    # -------------------- info → input_dict 변환 --------------------
    # def get_data_info(self, index):
    #     """VAD 스타일 API 호환(인덱스로 접근)."""
    #     return self.get_data_info_by_info(self.data_infos[index])

    def get_data_info_by_info(self, info, input_dict=None):
        """VAD가 기대하는 키들로 input_dict 구성."""
        # 기본 메타
        if input_dict is None:
            input_dict = dict(
                token=info.get('token', f"{info['scene_token']}_{int(info['frame_idx'])}"),
                img_filename=[],  # 아래서 채움
                lidar_path=os.path.join(
                    self.data_root, info['scene_token'], 'LIDAR_6', f"{int(info['frame_idx'])}_Intensity.bin"
                ),
                sweeps=[],
                ego2global_translation=info['ego2global_translation'],
                ego2global_rotation=info['ego2global_rotation'],
                lidar2ego_translation=info['lidar2ego_translation'],
                lidar2ego_rotation=info['lidar2ego_rotation'],
                prev=info.get('prev', ''),  # 사용하지 않아도 placeholder
                next=info.get('next', ''),
                scene_token=info['scene_token'],
                can_bus=np.asarray(info.get('can_bus', np.zeros(18, np.float32)), dtype=np.float32),
                frame_idx=int(info['frame_idx']),
                timestamp=float(info['timestamp']),
                fut_valid_flag=bool(info.get('fut_valid_flag', True)),
                map_location=info.get('map_location', 'morai'),

                # Ego futures/history (각 샘플은 (T,·) / (H,·) 형태 — 큐에서 (Q,·)로 스택됨)
                ego_his_trajs=np.asarray(info.get('gt_ego_his_trajs', np.zeros((0, 2), np.float32)), dtype=np.float32),
                ego_fut_trajs=np.asarray(info.get('gt_ego_fut_trajs', np.zeros((1, 2), np.float32)), dtype=np.float32),
                ego_fut_masks=np.asarray(info.get('gt_ego_fut_masks', np.ones((1,), np.float32)), dtype=np.float32),
                ego_fut_cmd=np.asarray(info.get('gt_ego_fut_cmd', np.zeros((3,), np.float32)), dtype=np.float32),
                ego_lcf_feat=np.asarray(info.get('gt_ego_lcf_feat', np.zeros((9,), np.float32)), dtype=np.float32),
            )

        # sweeps 그대로 복원 (numpy → list 방지)
        for s in info.get('sweeps', []):
            rot = s['sensor2lidar_rotation']
            trans = s['sensor2lidar_translation']
            input_dict['sweeps'].append(dict(
                data_path=s['data_path'],
                sensor2lidar_rotation=(rot.tolist() if hasattr(rot, 'tolist') else rot),
                sensor2lidar_translation=(trans.tolist() if hasattr(trans, 'tolist') else trans),
                timestamp=float(s['timestamp'])
            ))

        # 카메라들
        cams = info.get('cams', {})
        lidar_q = Quaternion(input_dict['lidar2ego_rotation'])
        R_le = lidar_q.rotation_matrix
        t_le = np.array(input_dict['lidar2ego_translation'], dtype=np.float32)

        cam_intrinsic, lidar2cam, lidar2img = [], [], []
        cam_order = sorted(cams.keys(), key=lambda k: int(k.split('_')[-1])) if len(cams) > 0 else [f'CAMERA_{i}' for i in range(1, 6)]
        for cam_key in cam_order:
            cam = cams.get(cam_key, None)
            # 이미지 경로: info에 있으면 사용, 없으면 규칙적으로 생성
            if cam and 'data_path' in cam:
                img_path = cam['data_path']
            else:
                img_path = os.path.join(self.data_root, info['scene_token'], cam_key, f"{int(info['frame_idx'])}_Intensity.jpeg")
            input_dict['img_filename'].append(img_path)

            # 내/외부 파라미터
            if cam:
                K = np.array(cam['cam_intrinsic'], dtype=np.float32)
                cam_intrinsic.append(K)

                # sensor2ego (Cam->Ego)
                R_se = Quaternion(cam['sensor2ego_rotation']).rotation_matrix
                t_se = np.array(cam['sensor2ego_translation'], dtype=np.float32)

                # sensor2lidar (Cam->LiDAR) : R_sl = R_le.T @ R_se,  t_sl = R_le.T @ (t_se - t_le)
                if 'sensor2lidar_rotation' in cam and 'sensor2lidar_translation' in cam:
                    R_sl = Quaternion(cam['sensor2lidar_rotation']).rotation_matrix
                    t_sl = np.array(cam['sensor2lidar_translation'], dtype=np.float32)
                else:
                    R_sl = R_le.T @ R_se
                    t_sl = R_le.T @ (t_se - t_le)

                # LiDAR->Cam (R_lc,t_lc) = (R_sl,t_sl)^{-1}
                R_lc = R_sl.T
                t_lc = -R_sl.T @ t_sl
                lidar2cam.append(np.hstack([R_lc, t_lc.reshape(3, 1)]))

                # LiDAR->Img: P = K [R|t]
                P3x4 = K @ np.hstack([R_lc, t_lc.reshape(3, 1)])
                P4 = np.eye(4, dtype=np.float32)
                P4[:3, :4] = P3x4.astype(np.float32)
                lidar2img.append(P4)
            else:
                assert False, f"Camera {cam_key} info is missing in data, please check your file."

        input_dict.update(
            cam_intrinsic=cam_intrinsic,
            lidar2cam=lidar2cam,
            lidar2img=lidar2img
        )
        
        annos = self.get_ann_info(info)
        input_dict['ann_info'] = annos
        
        return input_dict

    # -------------------- ann 변환 (기존 로직 재사용) --------------------
    def get_ann_info(self, info):
        """info(dict)에서 gt를 꺼내 mmdet3d 포맷으로 변환."""
        # if info is None:
            # info = self.data_infos[index]

        if self.use_valid_flag:
            mask = info['valid_flag']
        else:
            mask = info['num_lidar_pts'] > 0

        gt_bboxes_3d = info['gt_boxes'][mask]
        gt_names_3d = info['gt_names'][mask]

        gt_labels_3d = []
        for obj_name in gt_names_3d:
            if self.CLASSES and obj_name in self.CLASSES:
                gt_labels_3d.append(self.CLASSES.index(obj_name))
            else:
                gt_labels_3d.append(-1)
        gt_labels_3d = np.array(gt_labels_3d, dtype=np.int64)

        if self.with_velocity:
            gt_velocity = info['gt_velocity'][mask]
            nan_mask = np.isnan(gt_velocity[:, 0])
            gt_velocity[nan_mask] = [0.0, 0.0]
            gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity], axis=-1)

        attr_labels = None
        if self.with_attr:
            gt_fut_trajs = info['gt_agent_fut_trajs'][mask]          # (N, T*2) 또는 (N, T, 2)
            if gt_fut_trajs.ndim == 3:
                gt_fut_trajs = gt_fut_trajs.reshape(gt_fut_trajs.shape[0], -1)
            gt_fut_masks = info['gt_agent_fut_masks'][mask]          # (N, T)
            gt_fut_goal  = info['gt_agent_fut_goal'][mask]           # (N,)
            gt_lcf_feat  = info['gt_agent_lcf_feat'][mask]           # (N, 9)
            gt_fut_yaw   = info.get('gt_agent_fut_yaw', np.zeros((info['gt_agent_fut_masks'].shape[0], info['gt_agent_fut_masks'].shape[1]), np.float32))[mask]
            attr_labels = np.concatenate(
                [gt_fut_trajs, gt_fut_masks, gt_fut_goal[..., None], gt_lcf_feat, gt_fut_yaw], axis=-1
            ).astype(np.float32)

        # nuScenes → KITTI origin 변경(중심 z=0 보정)
        gt_bboxes_3d = LiDARInstance3DBoxes(
            gt_bboxes_3d, box_dim=gt_bboxes_3d.shape[-1], origin=(0.5, 0.5, 0.5)
        )

        return dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            gt_names=gt_names_3d,
            attr_labels=attr_labels
        )

    # -------------------- 파이프라인 유틸 --------------------
    def pre_pipeline(self, results):
        """파이프라인 앞단 메타 키 세팅 (nuScenes VAD 호환)."""
        results['img_fields'] = []
        results['bbox3d_fields'] = []
        # 결과에 따라 필요시 추가 키 세팅 가능

    def vectormap_pipeline(self, example, input_dict):
        """맵 벡터가 필요 없으면 그대로 통과. 필요 시 VAD의 vector_map 연동."""
        return example

    def union2one(self, queue):
        """
        convert sample queue into one single sample.
        """
        imgs_list = [each['img'].data for each in queue]
        cmds_list = [each['ego_fut_cmd'].data for each in queue]
        trajs_list = [each['ego_fut_trajs'].data for each in queue]
        masks_list = [each['ego_fut_masks'].data for each in queue]
        metas_map = {}
        prev_pos = None
        prev_angle = None
        for i, each in enumerate(queue):
            metas_map[i] = each['img_metas'].data
            if i == 0:
                metas_map[i]['prev_bev'] = False
                prev_pos = copy.deepcopy(metas_map[i]['can_bus'][:3])
                prev_angle = copy.deepcopy(metas_map[i]['can_bus'][-1])
                metas_map[i]['can_bus'][:3] = 0
                metas_map[i]['can_bus'][-1] = 0
            else:
                metas_map[i]['prev_bev'] = True
                tmp_pos = copy.deepcopy(metas_map[i]['can_bus'][:3])
                tmp_angle = copy.deepcopy(metas_map[i]['can_bus'][-1])
                metas_map[i]['can_bus'][:3] -= prev_pos
                metas_map[i]['can_bus'][-1] -= prev_angle
                prev_pos = copy.deepcopy(tmp_pos)
                prev_angle = copy.deepcopy(tmp_angle)

        queue[-1]['img'] = DC(torch.stack(imgs_list),
                              cpu_only=False, stack=True)
        queue[-1]['ego_fut_cmd']= DC(torch.stack(cmds_list),
                              cpu_only=False, stack=True)
        queue[-1]['ego_fut_trajs']= DC(torch.stack(trajs_list),
                              cpu_only=False, stack=True)
        queue[-1]['ego_fut_masks']= DC(torch.stack(masks_list),
                              cpu_only=False, stack=True)
        queue[-1]['img_metas'] = DC(metas_map, cpu_only=True)
        queue = queue[-1]
        return queue


    def _get_info_by_scene_frame(self, scene_token, frame_idx):
        info = self.data_infos[self._scene_frame_to_idx[scene_token][int(frame_idx)]]
        first_idx = self._scene_sorted_frames[info['scene_token']][0]
        last_idx = self._scene_sorted_frames[info['scene_token']][-1]
        input_dict = dict(
            sample_idx = info['token'],
            img_filename=[], 
            pts_filename=info['lidar_path'],
            prev=max(int(info['frame_idx']) - self.interval, first_idx),
            next=min(int(info['frame_idx']) + self.interval, last_idx),
            sweeps=info['sweeps'],
            ego2global_translation=info['ego2global_translation'],
            ego2global_rotation=info['ego2global_rotation'],
            lidar2ego_translation=info['lidar2ego_translation'],
            lidar2ego_rotation=info['lidar2ego_rotation'],
            scene_token=info['scene_token'],
            can_bus=info['can_bus'],
            frame_idx=info['frame_idx'],
            timestamp=info['timestamp'],
            fut_valid_flag=info['fut_valid_flag'],
            map_location=info['map_location'],
            ego_his_trajs=info['gt_ego_his_trajs'],
            ego_fut_trajs=info['gt_ego_fut_trajs'],
            ego_fut_masks=info['gt_ego_fut_masks'],
            ego_fut_cmd=info['gt_ego_fut_cmd'],
            ego_lcf_feat=info['gt_ego_lcf_feat']
        )
        return input_dict, info
    
    
class VectorizedLocalMap(object):
    CLASS2LABEL = {
        'road_divider': 0,
        'lane_divider': 0,
        'ped_crossing': 1,
        'contours': 2,
        'others': -1
    }
    def __init__(self,
                 dataroot,
                 patch_size,
                 map_classes=['divider','ped_crossing','boundary'],
                 line_classes=['road_divider', 'lane_divider'],
                 ped_crossing_classes=['ped_crossing'],
                 contour_classes=['road_segment', 'lane'],
                 sample_dist=1,
                 num_samples=250,
                 padding=False,
                 fixed_ptsnum_per_line=-1,
                 padding_value=-10000,):
        '''
        Args:
            fixed_ptsnum_per_line = -1 : no fixed num
        '''
        super().__init__()
        self.data_root = dataroot
        self.MAPS = ['boston-seaport', 'singapore-hollandvillage',
                     'singapore-onenorth', 'singapore-queenstown']
        self.vec_classes = map_classes
        self.line_classes = line_classes
        self.ped_crossing_classes = ped_crossing_classes
        self.polygon_classes = contour_classes
        self.map_explorer = {}
        for loc in self.MAPS:
            self.map_explorer[loc] = NuScenesMapExplorer(self.nusc_maps[loc])

        self.patch_size = patch_size
        self.sample_dist = sample_dist
        self.num_samples = num_samples
        self.padding = padding
        self.fixed_num = fixed_ptsnum_per_line
        self.padding_value = padding_value

    def gen_vectorized_samples(self, location, lidar2global_translation, lidar2global_rotation):
        '''
        use lidar2global to get gt map layers
        '''
        
        map_pose = lidar2global_translation[:2]
        rotation = Quaternion(lidar2global_rotation)

        patch_box = (map_pose[0], map_pose[1], self.patch_size[0], self.patch_size[1])
        patch_angle = quaternion_yaw(rotation) / np.pi * 180
        # import pdb;pdb.set_trace()
        vectors = []
        for vec_class in self.vec_classes:
            if vec_class == 'divider':
                line_geom = self.get_map_geom(patch_box, patch_angle, self.line_classes, location)
                line_instances_dict = self.line_geoms_to_instances(line_geom)     
                for line_type, instances in line_instances_dict.items():
                    for instance in instances:
                        vectors.append((instance, self.CLASS2LABEL.get(line_type, -1)))
            elif vec_class == 'ped_crossing':
                ped_geom = self.get_map_geom(patch_box, patch_angle, self.ped_crossing_classes, location)
                # ped_vector_list = self.ped_geoms_to_vectors(ped_geom)
                ped_instance_list = self.ped_poly_geoms_to_instances(ped_geom)
                # import pdb;pdb.set_trace()
                for instance in ped_instance_list:
                    vectors.append((instance, self.CLASS2LABEL.get('ped_crossing', -1)))
            elif vec_class == 'boundary':
                polygon_geom = self.get_map_geom(patch_box, patch_angle, self.polygon_classes, location)
                # import pdb;pdb.set_trace()
                poly_bound_list = self.poly_geoms_to_instances(polygon_geom)
                # import pdb;pdb.set_trace()
                for contour in poly_bound_list:
                    vectors.append((contour, self.CLASS2LABEL.get('contours', -1)))
            else:
                raise ValueError(f'WRONG vec_class: {vec_class}')

        # filter out -1
        filtered_vectors = []
        gt_pts_loc_3d = []
        gt_pts_num_3d = []
        gt_labels = []
        gt_instance = []
        for instance, type in vectors:
            if type != -1:
                gt_instance.append(instance)
                gt_labels.append(type)
        
        gt_instance = LiDARInstanceLines(gt_instance,self.sample_dist,
                        self.num_samples, self.padding, self.fixed_num,self.padding_value, patch_size=self.patch_size)

        anns_results = dict(
            gt_vecs_pts_loc=gt_instance,
            gt_vecs_label=gt_labels,

        )
        # import pdb;pdb.set_trace()
        return anns_results

    def get_map_geom(self, patch_box, patch_angle, layer_names, location):
        map_geom = []
        for layer_name in layer_names:
            if layer_name in self.line_classes:
                # import pdb;pdb.set_trace()
                geoms = self.get_divider_line(patch_box, patch_angle, layer_name, location)
                # import pdb;pdb.set_trace()
                # geoms = self.map_explorer[location]._get_layer_line(patch_box, patch_angle, layer_name)
                map_geom.append((layer_name, geoms))
            elif layer_name in self.polygon_classes:
                geoms = self.get_contour_line(patch_box, patch_angle, layer_name, location)
                # geoms = self.map_explorer[location]._get_layer_polygon(patch_box, patch_angle, layer_name)
                map_geom.append((layer_name, geoms))
            elif layer_name in self.ped_crossing_classes:
                geoms = self.get_ped_crossing_line(patch_box, patch_angle, location)
                # geoms = self.map_explorer[location]._get_layer_polygon(patch_box, patch_angle, layer_name)
                map_geom.append((layer_name, geoms))
        return map_geom

    def _one_type_line_geom_to_vectors(self, line_geom):
        line_vectors = []
        
        for line in line_geom:
            if not line.is_empty:
                if line.geom_type == 'MultiLineString':
                    for single_line in line.geoms:
                        line_vectors.append(self.sample_pts_from_line(single_line))
                elif line.geom_type == 'LineString':
                    line_vectors.append(self.sample_pts_from_line(line))
                else:
                    raise NotImplementedError
        return line_vectors

    def _one_type_line_geom_to_instances(self, line_geom):
        line_instances = []
        
        for line in line_geom:
            if not line.is_empty:
                if line.geom_type == 'MultiLineString':
                    for single_line in line.geoms:
                        line_instances.append(single_line)
                elif line.geom_type == 'LineString':
                    line_instances.append(line)
                else:
                    raise NotImplementedError
        return line_instances

    def poly_geoms_to_vectors(self, polygon_geom):
        roads = polygon_geom[0][1]
        lanes = polygon_geom[1][1]
        union_roads = ops.unary_union(roads)
        union_lanes = ops.unary_union(lanes)
        union_segments = ops.unary_union([union_roads, union_lanes])
        max_x = self.patch_size[1] / 2
        max_y = self.patch_size[0] / 2
        local_patch = box(-max_x + 0.2, -max_y + 0.2, max_x - 0.2, max_y - 0.2)
        exteriors = []
        interiors = []
        if union_segments.geom_type != 'MultiPolygon':
            union_segments = MultiPolygon([union_segments])
        for poly in union_segments.geoms:
            exteriors.append(poly.exterior)
            for inter in poly.interiors:
                interiors.append(inter)

        results = []
        for ext in exteriors:
            if ext.is_ccw:
                ext.coords = list(ext.coords)[::-1]
            lines = ext.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        for inter in interiors:
            if not inter.is_ccw:
                inter.coords = list(inter.coords)[::-1]
            lines = inter.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        return self._one_type_line_geom_to_vectors(results)

    def ped_poly_geoms_to_instances(self, ped_geom):
        # import pdb;pdb.set_trace()
        ped = ped_geom[0][1]
        union_segments = ops.unary_union(ped)
        max_x = self.patch_size[1] / 2
        max_y = self.patch_size[0] / 2
        # local_patch = box(-max_x + 0.2, -max_y + 0.2, max_x - 0.2, max_y - 0.2)
        local_patch = box(-max_x - 0.2, -max_y - 0.2, max_x + 0.2, max_y + 0.2)
        exteriors = []
        interiors = []
        if union_segments.geom_type != 'MultiPolygon':
            union_segments = MultiPolygon([union_segments])
        for poly in union_segments.geoms:
            exteriors.append(poly.exterior)
            for inter in poly.interiors:
                interiors.append(inter)

        results = []
        for ext in exteriors:
            if ext.is_ccw:
                ext.coords = list(ext.coords)[::-1]
            lines = ext.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        for inter in interiors:
            if not inter.is_ccw:
                inter.coords = list(inter.coords)[::-1]
            lines = inter.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        return self._one_type_line_geom_to_instances(results)


    def poly_geoms_to_instances(self, polygon_geom):
        roads = polygon_geom[0][1]
        lanes = polygon_geom[1][1]
        union_roads = ops.unary_union(roads)
        union_lanes = ops.unary_union(lanes)
        union_segments = ops.unary_union([union_roads, union_lanes])
        max_x = self.patch_size[1] / 2
        max_y = self.patch_size[0] / 2
        local_patch = box(-max_x + 0.2, -max_y + 0.2, max_x - 0.2, max_y - 0.2)
        exteriors = []
        interiors = []
        if union_segments.geom_type != 'MultiPolygon':
            union_segments = MultiPolygon([union_segments])
        for poly in union_segments.geoms:
            exteriors.append(poly.exterior)
            for inter in poly.interiors:
                interiors.append(inter)

        results = []
        for ext in exteriors:
            if ext.is_ccw:
                ext.coords = list(ext.coords)[::-1]
            lines = ext.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        for inter in interiors:
            if not inter.is_ccw:
                inter.coords = list(inter.coords)[::-1]
            lines = inter.intersection(local_patch)
            if isinstance(lines, MultiLineString):
                lines = ops.linemerge(lines)
            results.append(lines)

        return self._one_type_line_geom_to_instances(results)

    def line_geoms_to_vectors(self, line_geom):
        line_vectors_dict = dict()
        for line_type, a_type_of_lines in line_geom:
            one_type_vectors = self._one_type_line_geom_to_vectors(a_type_of_lines)
            line_vectors_dict[line_type] = one_type_vectors

        return line_vectors_dict
    def line_geoms_to_instances(self, line_geom):
        line_instances_dict = dict()
        for line_type, a_type_of_lines in line_geom:
            one_type_instances = self._one_type_line_geom_to_instances(a_type_of_lines)
            line_instances_dict[line_type] = one_type_instances

        return line_instances_dict

    def ped_geoms_to_vectors(self, ped_geom):
        ped_geom = ped_geom[0][1]
        union_ped = ops.unary_union(ped_geom)
        if union_ped.geom_type != 'MultiPolygon':
            union_ped = MultiPolygon([union_ped])

        max_x = self.patch_size[1] / 2
        max_y = self.patch_size[0] / 2
        local_patch = box(-max_x + 0.2, -max_y + 0.2, max_x - 0.2, max_y - 0.2)
        results = []
        for ped_poly in union_ped:
            # rect = ped_poly.minimum_rotated_rectangle
            ext = ped_poly.exterior
            if not ext.is_ccw:
                ext.coords = list(ext.coords)[::-1]
            lines = ext.intersection(local_patch)
            results.append(lines)

        return self._one_type_line_geom_to_vectors(results)

    def get_contour_line(self,patch_box,patch_angle,layer_name,location):
        if layer_name not in self.map_explorer[location].map_api.non_geometric_polygon_layers:
            raise ValueError('{} is not a polygonal layer'.format(layer_name))

        patch_x = patch_box[0]
        patch_y = patch_box[1]

        patch = self.map_explorer[location].get_patch_coord(patch_box, patch_angle)

        records = getattr(self.map_explorer[location].map_api, layer_name)

        polygon_list = []
        if layer_name == 'drivable_area':
            for record in records:
                polygons = [self.map_explorer[location].map_api.extract_polygon(polygon_token) for polygon_token in record['polygon_tokens']]

                for polygon in polygons:
                    new_polygon = polygon.intersection(patch)
                    if not new_polygon.is_empty:
                        new_polygon = affinity.rotate(new_polygon, -patch_angle,
                                                      origin=(patch_x, patch_y), use_radians=False)
                        new_polygon = affinity.affine_transform(new_polygon,
                                                                [1.0, 0.0, 0.0, 1.0, -patch_x, -patch_y])
                        if new_polygon.geom_type == 'Polygon':
                            new_polygon = MultiPolygon([new_polygon])
                        polygon_list.append(new_polygon)

        else:
            for record in records:
                polygon = self.map_explorer[location].map_api.extract_polygon(record['polygon_token'])

                if polygon.is_valid:
                    new_polygon = polygon.intersection(patch)
                    if not new_polygon.is_empty:
                        new_polygon = affinity.rotate(new_polygon, -patch_angle,
                                                      origin=(patch_x, patch_y), use_radians=False)
                        new_polygon = affinity.affine_transform(new_polygon,
                                                                [1.0, 0.0, 0.0, 1.0, -patch_x, -patch_y])
                        if new_polygon.geom_type == 'Polygon':
                            new_polygon = MultiPolygon([new_polygon])
                        polygon_list.append(new_polygon)

        return polygon_list

    def get_divider_line(self,patch_box,patch_angle,layer_name,location):
        if layer_name not in self.map_explorer[location].map_api.non_geometric_line_layers:
            raise ValueError("{} is not a line layer".format(layer_name))

        if layer_name == 'traffic_light':
            return None

        patch_x = patch_box[0]
        patch_y = patch_box[1]

        patch = self.map_explorer[location].get_patch_coord(patch_box, patch_angle)

        line_list = []
        records = getattr(self.map_explorer[location].map_api, layer_name)
        for record in records:
            line = self.map_explorer[location].map_api.extract_line(record['line_token'])
            if line.is_empty:  # Skip lines without nodes.
                continue

            new_line = line.intersection(patch)
            if not new_line.is_empty:
                new_line = affinity.rotate(new_line, -patch_angle, origin=(patch_x, patch_y), use_radians=False)
                new_line = affinity.affine_transform(new_line,
                                                     [1.0, 0.0, 0.0, 1.0, -patch_x, -patch_y])
                line_list.append(new_line)

        return line_list

    def get_ped_crossing_line(self, patch_box, patch_angle, location):
        patch_x = patch_box[0]
        patch_y = patch_box[1]

        patch = self.map_explorer[location].get_patch_coord(patch_box, patch_angle)
        polygon_list = []
        records = getattr(self.map_explorer[location].map_api, 'ped_crossing')
        # records = getattr(self.nusc_maps[location], 'ped_crossing')
        for record in records:
            polygon = self.map_explorer[location].map_api.extract_polygon(record['polygon_token'])
            if polygon.is_valid:
                new_polygon = polygon.intersection(patch)
                if not new_polygon.is_empty:
                    new_polygon = affinity.rotate(new_polygon, -patch_angle,
                                                      origin=(patch_x, patch_y), use_radians=False)
                    new_polygon = affinity.affine_transform(new_polygon,
                                                            [1.0, 0.0, 0.0, 1.0, -patch_x, -patch_y])
                    if new_polygon.geom_type == 'Polygon':
                        new_polygon = MultiPolygon([new_polygon])
                    polygon_list.append(new_polygon)

        return polygon_list

    def sample_pts_from_line(self, line):
        if self.fixed_num < 0:
            distances = np.arange(0, line.length, self.sample_dist)
            sampled_points = np.array([list(line.interpolate(distance).coords) for distance in distances]).reshape(-1, 2)
        else:
            # fixed number of points, so distance is line.length / self.fixed_num
            distances = np.linspace(0, line.length, self.fixed_num)
            sampled_points = np.array([list(line.interpolate(distance).coords) for distance in distances]).reshape(-1, 2)

            # tmpdistances = np.linspace(0, line.length, 2)
            # tmpsampled_points = np.array([list(line.interpolate(tmpdistance).coords) for tmpdistance in tmpdistances]).reshape(-1, 2)
        # import pdb;pdb.set_trace()
        # if self.normalize:
        #     sampled_points = sampled_points / np.array([self.patch_size[1], self.patch_size[0]])

        num_valid = len(sampled_points)

        if not self.padding or self.fixed_num > 0:
            # fixed num sample can return now!
            return sampled_points, num_valid

        # fixed distance sampling need padding!
        num_valid = len(sampled_points)

        if self.fixed_num < 0:
            if num_valid < self.num_samples:
                padding = np.zeros((self.num_samples - len(sampled_points), 2))
                sampled_points = np.concatenate([sampled_points, padding], axis=0)
            else:
                sampled_points = sampled_points[:self.num_samples, :]
                num_valid = self.num_samples

            # if self.normalize:
            #     sampled_points = sampled_points / np.array([self.patch_size[1], self.patch_size[0]])
            #     num_valid = len(sampled_points)

        return sampled_points, num_valid
