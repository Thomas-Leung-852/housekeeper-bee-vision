import cv2
import numpy as np
import traceback
from ultralytics import YOLO
from typing import List, Dict, Any

class YOLODetector:
    def __init__(self, custom_model_path: str = 'best.pt', world_model_path: str = 'yolov8x-worldv2.pt'):
        print("=" * 30)
        print("正在載入 AI 模型...")
        self.model_custom = YOLO(custom_model_path)
        self.model_world = YOLO(world_model_path)
        print(f"自定義模型已載入: {len(self.model_custom.names)} 個類別")
        print("YOLO-World v2 已載入")
        print("=" * 30)

    def _calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2

        x1_i, y1_i = max(x1_1, x1_2), max(y1_1, y1_2)
        x2_i, y2_i = min(x2_1, x2_2), min(y2_1, y2_2)

        if x2_i < x1_i or y2_i < y1_i:
            return 0.0

        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0.0

    def _aggregate_detections(self, all_detections: List[List[Dict]], iou_threshold: float = 0.5) -> List[Dict]:
        if not all_detections:
            return []
        flat_detections = [det for run in all_detections for det in run]
        if not flat_detections:
            return []

        grouped, used = [], [False] * len(flat_detections)
        for i, det1 in enumerate(flat_detections):
            if used[i]:
                continue
            group = [det1]
            used[i] = True
            for j, det2 in enumerate(flat_detections[i + 1:], i + 1):
                if not used[j] and det1['class'] == det2['class'] and det1['model'] == det2['model']:
                    if self._calculate_iou(det1['bbox'], det2['bbox']) >= iou_threshold:
                        group.append(det2)
                        used[j] = True
            grouped.append(group)

        aggregated = []
        for group in grouped:
            avg_bbox = [int(np.mean([d['bbox'][k] for d in group])) for k in range(4)]
            max_conf = max(d['confidence'] for d in group)
            aggregated.append({
                "bbox": avg_bbox,
                "confidence": round(max_conf, 4),
                "class": group[0]['class'],
                "model": group[0]['model'],
                "occurrences": len(group)
            })
        return sorted(aggregated, key=lambda x: x['confidence'], reverse=True)

    def _resolve_conflicts(self, custom_dets: List[Dict], world_dets: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """
        FIX 1: The original implementation simply concatenated both lists with no
        filtering at all (custom_dets + world_dets), meaning every object would be
        returned twice — once from each model. This inflates 'count' and causes
        duplicate detections in the response.

        Correct logic: for each pair of detections from different models, if IoU
        exceeds the threshold (same object), keep only the one with higher confidence.
        Detections that don't overlap with anything from the other model are kept as-is.
        """
        if not custom_dets:
            return world_dets
        if not world_dets:
            return custom_dets

        used_world = [False] * len(world_dets)
        final = []

        for c_det in custom_dets:
            best_iou = 0.0
            best_j = -1
            for j, w_det in enumerate(world_dets):
                if not used_world[j]:
                    iou = self._calculate_iou(c_det['bbox'], w_det['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j

            if best_iou >= iou_threshold and best_j >= 0:
                # Same object detected by both models — keep the higher-confidence one
                w_det = world_dets[best_j]
                final.append(c_det if c_det['confidence'] >= w_det['confidence'] else w_det)
                used_world[best_j] = True
            else:
                # Unique to custom model — keep it
                final.append(c_det)

        # Add any world detections that didn't overlap with any custom detection
        for j, w_det in enumerate(world_dets):
            if not used_world[j]:
                final.append(w_det)

        return sorted(final, key=lambda x: x['confidence'], reverse=True)

    def predict(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        主要接口：輸入圖片 bytes，回傳偵測結果與數量
        """
        try:
            # 1. 轉換格式
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            # FIX 2: No null check after imdecode. If the image bytes are corrupt or
            # an unsupported format is uploaded, img will be None and the model call
            # will crash with an unhelpful error. Added an explicit guard.
            if img is None:
                return {"status": "error", "message": "無法解碼圖片，請確認檔案格式是否正確 (jpg/png/bmp)", "count": 0}

            # 2. 執行偵測
            res_custom = self.model_custom(img, verbose=False)[0]
            res_world = self.model_world(img, verbose=False)[0]

            # 3. 提取數據
            # FIX 3: b.xyxy[0].tolist() returns floats from the tensor. Storing them
            # as floats is correct for IoU calculation — do NOT cast to int here as
            # the original type hint List[int] implied. Kept as float, updated type hint above.
            custom_dets = [
                {
                    "bbox": b.xyxy[0].tolist(),
                    "confidence": round(b.conf[0].item(), 4),
                    "class": self.model_custom.names[int(b.cls[0].item())],
                    "model": "custom"
                }
                for b in res_custom.boxes
            ]
            world_dets = [
                {
                    "bbox": b.xyxy[0].tolist(),
                    "confidence": round(b.conf[0].item(), 4),
                    "class": self.model_world.names[int(b.cls[0].item())],
                    "model": "world"
                }
                for b in res_world.boxes
            ]

            # 4. 衝突解決 (固定後不再重複計算同一物件)
            final_results = self._resolve_conflicts(custom_dets, world_dets)

            return {
                "status": "success",
                "count": len(final_results),
                "detections": final_results,
            }
        except Exception:
            return {"status": "error", "message": traceback.format_exc(), "count": 0}


# 實例化 (單例模式 — 模型只載入一次)
detector_instance = YOLODetector()
