from ultralytics import YOLO
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
from collections import defaultdict
from typing import List, Dict, Any
import traceback

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load both models
model_custom = YOLO('best.pt')  # Your custom trained model
model_world = YOLO('yolov8x-worldv2.pt')  # YOLO-World v2
#model_world = YOLO('yolov8s-worldv2.pt')  # YOLO-World v2

print("=" * 60)
print("MODELS LOADED")
print("=" * 60)
print(f"Custom model: {len(model_custom.names)} classes")
for i, name in model_custom.names.items():
    print(f"  {i}: {name}")
print(f"\nYOLO-World v2 model loaded")
print("=" * 60)


def calculate_iou(box1: List[int], box2: List[int]) -> float:
    """
    Calculate Intersection over Union (IoU) between two boxes.
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
    
    Returns:
        IoU value between 0 and 1
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection area
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union area
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def aggregate_detections(all_detections: List[List[Dict]], iou_threshold: float = 0.5) -> List[Dict]:
    """
    Aggregate detections from multiple runs, keeping those that appear consistently.
    Groups similar detections and returns averaged positions with maximum confidence.
    
    Args:
        all_detections: List of detection lists from multiple attempts
        iou_threshold: IoU threshold for grouping similar detections
    
    Returns:
        List of aggregated detections with averaged positions and stats
    """
    if not all_detections:
        return []
    
    # Flatten all detections
    flat_detections = [det for run in all_detections for det in run]
    
    if not flat_detections:
        return []
    
    # Group similar detections
    grouped = []
    used = [False] * len(flat_detections)
    
    for i, det1 in enumerate(flat_detections):
        if used[i]:
            continue
            
        group = [det1]
        used[i] = True
        
        for j, det2 in enumerate(flat_detections[i+1:], i+1):
            if used[j]:
                continue
                
            # Check if same class, same model, and overlapping
            if (det1['class'] == det2['class'] and 
                det1['model'] == det2['model']):
                iou = calculate_iou(det1['bbox'], det2['bbox'])
                if iou >= iou_threshold:
                    group.append(det2)
                    used[j] = True
        
        grouped.append(group)
    
    # Aggregate each group
    aggregated = []
    for group in grouped:
        # Average bounding box coordinates
        avg_bbox = [
            int(np.mean([d['bbox'][0] for d in group])),
            int(np.mean([d['bbox'][1] for d in group])),
            int(np.mean([d['bbox'][2] for d in group])),
            int(np.mean([d['bbox'][3] for d in group]))
        ]
        
        # Take maximum confidence
        max_conf = max(d['confidence'] for d in group)
        
        # Calculate average confidence
        avg_conf = np.mean([d['confidence'] for d in group])
        
        # Count occurrences
        occurrence_count = len(group)
        
        aggregated.append({
            "bbox": avg_bbox,
            "confidence": round(max_conf, 4),
            "confidence_avg": round(avg_conf, 4),
            "class": group[0]['class'],
            "model": group[0]['model'],
            "occurrences": occurrence_count,
            "detection_rate": round(occurrence_count / len(all_detections), 4)
        })
    
    # Sort by confidence (highest first)
    aggregated.sort(key=lambda x: x['confidence'], reverse=True)
    
    return aggregated


def resolve_conflicts(custom_detections: List[Dict], world_detections: List[Dict], 
                     iou_threshold: float = 0.5, 
                     custom_model_bias: float = 0.0) -> List[Dict]:
    """
    Resolve conflicts between custom model and YOLO-World detections.
    Picks the detection with higher confidence when objects overlap.
    
    Args:
        custom_detections: Detections from custom model
        world_detections: Detections from YOLO-World v2
        iou_threshold: IoU threshold to consider detections as overlapping
        custom_model_bias: Confidence bonus for custom model (0.0 to 1.0)
                          e.g., 0.1 means custom model gets +0.1 confidence boost
    
    Returns:
        Final list of detections with conflicts resolved based on confidence
    """
    final_detections = []
    custom_used = [False] * len(custom_detections)
    world_used = [False] * len(world_detections)
    
    # Find all overlapping pairs
    overlaps = []
    for i, custom_det in enumerate(custom_detections):
        for j, world_det in enumerate(world_detections):
            iou = calculate_iou(custom_det['bbox'], world_det['bbox'])
            if iou >= iou_threshold:
                overlaps.append({
                    'custom_idx': i,
                    'world_idx': j,
                    'iou': iou,
                    'custom_conf': custom_det['confidence'],
                    'world_conf': world_det['confidence'],
                    'custom_det': custom_det,
                    'world_det': world_det
                })
    
    # Resolve each overlap by picking the one with higher confidence
    for overlap in overlaps:
        custom_idx = overlap['custom_idx']
        world_idx = overlap['world_idx']
        
        # Skip if already used
        if custom_used[custom_idx] or world_used[world_idx]:
            continue
        
        # Apply bias to custom model (optional advantage)
        custom_conf_adjusted = overlap['custom_conf'] + custom_model_bias
        world_conf = overlap['world_conf']
        
        # Pick the one with higher confidence
        if custom_conf_adjusted >= world_conf:
            # Custom model wins
            winner = overlap['custom_det'].copy()
            loser = overlap['world_det']
            winner['won_conflict'] = {
                'against_model': 'yolo-world',
                'against_class': loser['class'],
                'against_confidence': loser['confidence'],
                'iou': round(overlap['iou'], 4),
                'reason': 'higher_confidence',
                'custom_conf': overlap['custom_conf'],
                'world_conf': world_conf,
                'bias_applied': custom_model_bias,
                'winner': 'custom'
            }
            custom_used[custom_idx] = True
            world_used[world_idx] = True
        else:
            # YOLO-World wins
            winner = overlap['world_det'].copy()
            loser = overlap['custom_det']
            winner['won_conflict'] = {
                'against_model': 'custom',
                'against_class': loser['class'],
                'against_confidence': loser['confidence'],
                'iou': round(overlap['iou'], 4),
                'reason': 'higher_confidence',
                'custom_conf': overlap['custom_conf'],
                'world_conf': world_conf,
                'bias_applied': custom_model_bias,
                'winner': 'yolo-world'
            }
            custom_used[custom_idx] = True
            world_used[world_idx] = True
        
        final_detections.append(winner)
    
    # Add remaining non-overlapping detections from custom model
    for i, custom_det in enumerate(custom_detections):
        if not custom_used[i]:
            final_detections.append(custom_det)
    
    # Add remaining non-overlapping detections from world model
    for j, world_det in enumerate(world_detections):
        if not world_used[j]:
            final_detections.append(world_det)
    
    # Sort by confidence
    final_detections.sort(key=lambda x: x['confidence'], reverse=True)
    
    return final_detections


@app.post("/detect")
async def detect_objects(
    file: UploadFile = File(...),
    use_custom_model: bool = True,
    use_world_model: bool = True,
    world_classes: str = "",
    num_attempts: int = 10,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    min_detection_rate: float = 0.3,
    conflict_iou_threshold: float = 0.5,
    custom_model_bias: float = 0.1
):
    """
    Detect objects using custom model and/or YOLO-World v2 with multiple attempts.
    When conflicts occur (overlapping detections), the one with higher confidence wins.
    
    Args:
        file: Image file to process
        use_custom_model: Use custom trained model (default: True)
        use_world_model: Use YOLO-World v2 model (default: True)
        world_classes: Comma-separated class names for YOLO-World (optional)
                      e.g., "person,car,bottle,cable"
        num_attempts: Number of detection attempts per model (default: 10)
        confidence_threshold: Minimum confidence for initial detections (default: 0.25)
        iou_threshold: IoU threshold for grouping similar detections (default: 0.5)
        min_detection_rate: Minimum detection rate to keep an object (default: 0.3)
                           e.g., 0.3 means object must appear in 30% of attempts
        conflict_iou_threshold: IoU threshold for resolving conflicts (default: 0.5)
        custom_model_bias: Confidence bonus for custom model, 0.0-1.0 (default: 0.1)
                          Set to 0.0 for pure confidence-based selection
                          Set to 0.1 to give custom model slight advantage
    
    Returns:
        JSON with detections, summary statistics, and conflict resolution details
    """
    try:
        # Read and decode image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {
                "error": "Failed to decode image",
                "detections": [],
                "summary": {}
            }
        
        custom_aggregated = []
        world_aggregated = []
        
        # Run custom model detection N times
        if use_custom_model:
            print(f"Running custom model {num_attempts} times...")
            all_custom_detections = []
            
            for attempt in range(num_attempts):
                results = model_custom(img, conf=confidence_threshold, verbose=False)
                
                attempt_detections = []
                for result in results:
                    if result.boxes is not None:
                        for box in result.boxes:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            conf = float(box.conf[0])
                            cls = int(box.cls[0])
                            
                            attempt_detections.append({
                                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                                "confidence": conf,
                                "class": model_custom.names[cls],
                                "model": "custom"
                            })
                
                all_custom_detections.append(attempt_detections)
            
            # Aggregate custom model results
            custom_aggregated = aggregate_detections(all_custom_detections, iou_threshold)
            
            # Filter by minimum detection rate
            custom_aggregated = [
                d for d in custom_aggregated 
                if d['detection_rate'] >= min_detection_rate
            ]
            print(f"Custom model: {len(custom_aggregated)} objects after aggregation")
        
        # Run YOLO-World v2 detection N times
        if use_world_model:
            print(f"Running YOLO-World v2 {num_attempts} times...")
            
            # Set classes for YOLO-World if provided
            if world_classes:
                class_list = [c.strip() for c in world_classes.split(',') if c.strip()]
                model_world.set_classes(class_list)
                print(f"YOLO-World classes set to: {class_list}")
            
            all_world_detections = []
            
            for attempt in range(num_attempts):
                results = model_world(img, conf=confidence_threshold, verbose=False)
                
                attempt_detections = []
                for result in results:
                    if result.boxes is not None:
                        for box in result.boxes:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            conf = float(box.conf[0])
                            cls = int(box.cls[0])
                            
                            attempt_detections.append({
                                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                                "confidence": conf,
                                "class": result.names[cls],
                                "model": "yolo-world"
                            })
                
                all_world_detections.append(attempt_detections)
            
            # Aggregate YOLO-World results
            world_aggregated = aggregate_detections(all_world_detections, iou_threshold)
            
            # Filter by minimum detection rate
            world_aggregated = [
                d for d in world_aggregated 
                if d['detection_rate'] >= min_detection_rate
            ]
            print(f"YOLO-World: {len(world_aggregated)} objects after aggregation")
        
        # Resolve conflicts based on confidence (with optional bias)
        print("Resolving conflicts...")
        final_detections = resolve_conflicts(
            custom_aggregated, 
            world_aggregated, 
            conflict_iou_threshold,
            custom_model_bias
        )
        
        # Count unique objects by class
        class_counts = defaultdict(int)
        model_counts = defaultdict(int)
        for det in final_detections:
            class_counts[det['class']] += 1
            model_counts[det['model']] += 1
        
        unique_classes = sorted(class_counts.keys())
        
        # Count conflicts resolved
        conflicts_resolved = sum(
            1 for d in final_detections 
            if 'won_conflict' in d
        )
        
        # Count which model won more conflicts
        conflict_winners = defaultdict(int)
        for d in final_detections:
            if 'won_conflict' in d:
                conflict_winners[d['model']] += 1
        
        print(f"Final result: {len(final_detections)} objects, {conflicts_resolved} conflicts resolved")
        
        return {
            "success": True,
            "detections": final_detections,
            "summary": {
                "total_objects": len(final_detections),
                "unique_classes": unique_classes,
                "class_counts": dict(class_counts),
                "model_counts": dict(model_counts),
                "conflicts": {
                    "total_conflicts": conflicts_resolved,
                    "winners": dict(conflict_winners)
                },
                "parameters": {
                    "custom_model_bias": custom_model_bias,
                    "num_attempts_per_model": num_attempts,
                    "confidence_threshold": confidence_threshold,
                    "iou_threshold": iou_threshold,
                    "conflict_iou_threshold": conflict_iou_threshold,
                    "min_detection_rate": min_detection_rate
                },
                "image_size": {
                    "width": img.shape[1],
                    "height": img.shape[0]
                },
                "models_used": {
                    "custom": use_custom_model,
                    "yolo-world": use_world_model
                }
            }
        }
    
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
            "detections": [],
            "summary": {}
        }


@app.get("/")
async def root():
    return {
        "message": "Dual Model Detection API: Custom Model + YOLO-World v2",
        "version": "1.0.0",
        "features": [
            "Multiple detection attempts per model for better accuracy",
            "Confidence-based conflict resolution with optional bias",
            "Aggregation of detections across attempts",
            "Support for both custom trained model and YOLO-World v2"
        ],
        "conflict_resolution": {
            "strategy": "When two models detect overlapping objects (IoU > threshold):",
            "rule": "The detection with HIGHER CONFIDENCE wins",
            "bias": "Optional bias can be added to favor custom model"
        },
        "models": {
            "custom": {
                "file": "best.pt",
                "classes": list(model_custom.names.values()),
                "num_classes": len(model_custom.names)
            },
            "yolo-world": {
                "file": "yolov8x-worldv2.pt",
                "type": "Open vocabulary detection",
                "description": "Can detect any object by name"
            }
        },
        "usage": {
            "endpoint": "/detect",
            "method": "POST",
            "parameters": {
                "file": "Image file (required)",
                "use_custom_model": "Use custom model (default: True)",
                "use_world_model": "Use YOLO-World v2 (default: True)",
                "world_classes": "Comma-separated class names for YOLO-World",
                "num_attempts": "Number of detection attempts (default: 10)",
                "confidence_threshold": "Minimum confidence (default: 0.25)",
                "iou_threshold": "IoU for grouping detections (default: 0.5)",
                "min_detection_rate": "Minimum detection rate (default: 0.3)",
                "conflict_iou_threshold": "IoU for conflict resolution (default: 0.5)",
                "custom_model_bias": "Confidence bonus for custom model (default: 0.1)"
            }
        },
        "examples": {
            "basic": "curl -X POST -F 'file=@image.jpg' http://localhost:8000/detect",
            "with_world_classes": "curl -X POST -F 'file=@image.jpg' -F 'world_classes=person,bottle,cable' http://localhost:8000/detect",
            "no_bias": "curl -X POST -F 'file=@image.jpg' -F 'custom_model_bias=0.0' http://localhost:8000/detect",
            "more_attempts": "curl -X POST -F 'file=@image.jpg' -F 'num_attempts=20' http://localhost:8000/detect"
        }
    }


@app.get("/models")
async def get_models_info():
    """Get detailed information about loaded models."""
    return {
        "custom_model": {
            "name": "best.pt",
            "type": "Custom trained YOLO model",
            "classes": {i: name for i, name in model_custom.names.items()},
            "num_classes": len(model_custom.names)
        },
        "yolo_world_model": {
            "name": "yolov8x-worldv2.pt",
            "type": "YOLO-World v2 - Open vocabulary object detection",
            "description": "Can detect any object by specifying class names",
            "usage": "Set 'world_classes' parameter with comma-separated object names"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": {
            "custom": model_custom is not None,
            "yolo-world": model_world is not None
        }
    }


if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 60)
    print("Starting Dual Model Detection API Server")
    print("=" * 60)
    print("Custom model classes:", list(model_custom.names.values()))
    print("Access API documentation at: http://localhost:8000/docs")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)