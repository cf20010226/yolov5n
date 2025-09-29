# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Run YOLOv5 detection inference on images, videos, directories, globs, YouTube, webcam, streams, etc.
"""

import argparse
import csv
import os
import platform
import sys
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from ultralytics.utils.plotting import Annotator, colors, save_one_box

from models.common import DetectMultiBackend
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadScreenshots, LoadStreams
from utils.general import (
    LOGGER,
    Profile,
    check_file,
    check_img_size,
    check_imshow,
    check_requirements,
    colorstr,
    cv2,
    increment_path,
    non_max_suppression,
    print_args,
    scale_boxes,
    strip_optimizer,
    xyxy2xywh,
)
from utils.torch_utils import select_device, smart_inference_mode

# ----------------------------
# 预处理 / 后处理
# ----------------------------

def preprocess(im, device, fp16=False):
    """
    预处理（把 dataloader 返回的 `im` 转为模型输入 tensor） - 可移植到 C 的步骤注释如下。

    参数：
        im (np.ndarray 或 等价数组)：来自 dataloader 的图像数据，YOLOv5 的 dataloader（LoadImages/LoadStreams）
            通常返回的 im 是 shape=(C, H, W) 的 numpy 数组（CHW 格式），dtype=uint8 或 float（0-255）。
            注意：如果你的数据来源不是 dataloader（原始 BGR HWC），请在 C 端先实现`letterbox`与通道转换。
        device (torch.device)：目标运行设备（cpu 或 cuda）。该函数会把 tensor 移动到 device。
        fp16 (bool)：是否使用半精度（float16）。如果芯片不支持 float16，可设为 False。

    返回：
        im_t (torch.Tensor)：形状为 (B, C, H, W) 的 tensor（B=1），dtype 为 float32 或 float16，数值范围 [0.0, 1.0]。
    说明（重要 — 需在 C 端对应实现）：
    -----------------------------------------------------------------------------
    YOLOv5 在 dataloader 中通常做了以下预处理（若 dataloader 没做，C 端必须实现）：
      1) letterbox（保持宽高比缩放并在两侧填充），返回：resized+padded 图像、缩放比例 r、padding (dw, dh)
         算法：
            r = min(new_h / h0, new_w / w0)  # new_h/new_w 是模型输入尺寸（例如 640）
            new_unpad_w = round(w0 * r)
            new_unpad_h = round(h0 * r)
            dw = (new_w - new_unpad_w) / 2  # 左右各填充 dw
            dh = (new_h - new_unpad_h) / 2  # 上下各填充 dh
            // 先 resize 到 (new_unpad_w, new_unpad_h)，再在四边用常数(114,114,114)填充到 (new_w,new_h)
      2) BGR -> RGB （OpenCV 读图为 BGR，模型通常需要 RGB）
      3) HWC -> CHW（通道维度放前）
      4) 转为 float（uint8 -> float32），然后除以 255 -> 归一化到 [0,1]
      5) If use FP16: cast to float16
      6) 在前面加 batch 维度（B=1）
    -----------------------------------------------------------------------------
    在 Python 端（本函数）我们做的是 dataloader 输出的最后一步转换（numpy -> torch tensor -> /255 -> to(device)）
    具体实现（与原 detect.py 中行为一致）：
    """
    # 注意：这里假设传入的 im 已经是 dataloader 输出（通常为 CHW uint8），
    # 因此我们只做：numpy -> torch -> dtype 转换 -> 归一化 -> move to device -> 扩 batch dim
    im_t = torch.from_numpy(im).to(device)  # numpy -> torch tensor；注意：如果 im 已经是 float32，这里不改变数据
    im_t = im_t.half() if fp16 else im_t.float()  # uint8 -> fp32 或 fp16
    # 0-255 -> 0.0-1.0
    im_t /= 255.0
    # add batch dim if missing
    if im_t.ndim == 3:
        im_t = im_t.unsqueeze(0)
    return im_t


def postprocess(pred, im_shape, im0s, conf_thres, iou_thres, classes, agnostic_nms, max_det):
    """
    后处理：包含 NMS 与坐标从模型输入尺度映射回原图尺度（已做 scale_boxes）
    此函数返回与原版 non_max_suppression + scale_boxes 等价的结果，以便后续画框/保存。

    参数：
        pred: 模型原始输出（模型返回值），格式与原版 detect.py 一致（可传入 model(im, ...) 的输出）
        im_shape: 模型输入的空间维度 (H_in, W_in) -> 通常为 im.shape[2:], 即模型实际输入尺寸
        im0s: 原始图像或原始图像列表（未缩放、未填充的原始 BGR 图像），用于映射坐标回原图
        conf_thres: 置信度阈值（objectness threshold）
        iou_thres: NMS IoU 阈值
        classes, agnostic_nms, max_det: 传递给 non_max_suppression 的参数（与原版一致）

    返回：
        pred_nms: NMS 后并且坐标已经被缩放到原图尺度的列表（长度 = batch_size），每个元素为 tensor shape(nx6)：[x1,y1,x2,y2,conf,cls]

    关键细节与可移植到 C 的实现提示：
    -------------------------------------------------------------------------
    1) non_max_suppression：
       - 输入：模型预测（通常为 shape [B, N, 5+num_classes]）包含 [x,y,w,h,obj_conf,class_probs...]
       - 步骤（逐图像处理）：
         a) 对每一个候选框，计算每个类别的得分 = obj_conf * class_prob
         b) 过滤掉得分 < conf_thres 的候选
         c) 对剩余候选，按类别或类别无关（agnostic）分别做 NMS：
            - 对同一类别的所有 box 按 score 降序排序
            - 逐个选择最高分 box，计算它与其他 box 的 IoU（交并比）
            - 若 IoU > iou_thres，丢弃被覆盖的 box
            - IoU 公式： IoU = area(intersection) / area(union)
         d) 保留至多 max_det 个检测结果
       - 提示（C 实现注意事项）：
         - 使用浮点数精度要求（float32 vs float16），建议 NMS 在 float32 下执行以保证稳定性
         - IoU 中的坐标应为绝对像素坐标或一致的尺度（此处 NMS 在模型输出尺度上做）
    2) 坐标转换（scale_boxes）：
       - non_max_suppression 返回的 box 在模型输入尺度（例如 640x640）上，需映射回原始图像尺度（im0.shape）
       - 原理：如果使用 letterbox 缩放/填充，则映射步骤是：
            det[:, :4] = scale_boxes(im_shape, det[:, :4], im0.shape)
         scale_boxes 内部做：
            gain = min(im_shape[0] / im0_h, im_shape[1] / im0_w)
            pad_w = (im_shape[1] - im0_w * gain) / 2
            pad_h = (im_shape[0] - im0_h * gain) / 2
            x1 = (x1 - pad_w) / gain
            y1 = (y1 - pad_h) / gain
            x2 = (x2 - pad_w) / gain
            y2 = (y2 - pad_h) / gain
         并进行裁剪：确保坐标在 [0, w0-1] / [0, h0-1] 之间。
       - 提示（C 实现注意事项）：
         - 要保证与预处理时使用的 letterbox 的 gain 和 padding 一致（同样的四舍五入规则）
         - 建议在 C 端写一个专门的 scale_boxes 函数，输入 model_input_size、orig_h、orig_w 即可复现

    3) 返回值格式与后续兼容性（与原版一致）
       - postprocess 返回的 pred_nms 与原版 `pred = non_max_suppression(...); det[:, :4]=scale_boxes(...);` 相同
       - so: 后续代码 `for i, det in enumerate(pred):` 不需要修改

    实现（直接复用原版 non_max_suppression 与 scale_boxes）：
    -------------------------------------------------------------------------
    """
    # 调用原版 non_max_suppression 得到 list[tensor]（长度 = batch size）
    pred_nms = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)

    # 将每个图像的 bbox 坐标从模型输入尺度映射回原始图像尺度
    # im_shape: e.g. (H_in, W_in) -> 传入时请使用 im.shape[2:]
    # im0s: 如果是 webcam，则是列表形式；如果是 image 则是单张 ndarray
    bs = len(pred_nms)
    for i in range(bs):
        det = pred_nms[i]  # tensor (n,6) or None
        if det is None or det.shape[0] == 0:
            continue
        # 选择对应的原始图像尺寸
        # 当 im0s 为列表（webcam/streams），用 im0s[i], 否则用 im0s（单张）
        im0 = im0s[i] if isinstance(im0s, (list, tuple)) else im0s
        # scale_boxes 使用 (h_in, w_in) 和 im0.shape 进行映射
        det[:, :4] = scale_boxes(im_shape, det[:, :4], im0.shape).round()
        pred_nms[i] = det
    return pred_nms



@smart_inference_mode()
def run(
    weights=ROOT / "yolov5s.pt",  # model path or triton URL
    source=ROOT / "data/images",  # file/dir/URL/glob/screen/0(webcam)
    data=ROOT / "data/coco128.yaml",  # dataset.yaml path
    imgsz=(640, 640),  # inference size (height, width)
    conf_thres=0.25,  # confidence threshold
    iou_thres=0.45,  # NMS IOU threshold
    max_det=1000,  # maximum detections per image
    device="",  # cuda device, i.e. 0 or 0,1,2,3 or cpu
    view_img=False,  # show results
    save_txt=False,  # save results to *.txt
    save_format=0,  # save boxes coordinates in YOLO format or Pascal-VOC format (0 for YOLO and 1 for Pascal-VOC)
    save_csv=False,  # save results in CSV format
    save_conf=False,  # save confidences in --save-txt labels
    save_crop=False,  # save cropped prediction boxes
    nosave=False,  # do not save images/videos
    classes=None,  # filter by class: --class 0, or --class 0 2 3
    agnostic_nms=False,  # class-agnostic NMS
    augment=False,  # augmented inference
    visualize=False,  # visualize features
    update=False,  # update all models
    project=ROOT / "runs/detect",  # save results to project/name
    name="exp",  # save results to project/name
    exist_ok=False,  # existing project/name ok, do not increment
    line_thickness=3,  # bounding box thickness (pixels)
    hide_labels=False,  # hide labels
    hide_conf=False,  # hide confidences
    half=False,  # use FP16 half-precision inference
    dnn=False,  # use OpenCV DNN for ONNX inference
    vid_stride=1,  # video frame-rate stride
):
    # 检查源类型：是文件、URL还是摄像头？
    source = str(source)
    save_img = not nosave and not source.endswith(".txt")  # save inference images
    is_file = Path(source).suffix[1:] in (IMG_FORMATS + VID_FORMATS)
    is_url = source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
    webcam = source.isnumeric() or source.endswith(".streams") or (is_url and not is_file)
    screenshot = source.lower().startswith("screen")
    if is_url and is_file:
        source = check_file(source)  # download

    # 创建保存结果的目录
    save_dir = increment_path(Path(project) / name, exist_ok=exist_ok)  # increment run
    (save_dir / "labels" if save_txt else save_dir).mkdir(parents=True, exist_ok=True)  # make dir

    device = select_device(device)
    model = DetectMultiBackend(weights, device=device, dnn=dnn, data=data, fp16=half)
    stride, names, pt = model.stride, model.names, model.pt
    imgsz = check_img_size(imgsz, s=stride)  # check image size

    # Dataloader
    bs = 1  # batch_size
    if webcam:
        view_img = check_imshow(warn=True)
        dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
        bs = len(dataset)
    elif screenshot:
        dataset = LoadScreenshots(source, img_size=imgsz, stride=stride, auto=pt)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
    vid_path, vid_writer = [None] * bs, [None] * bs

    # Run inference
    model.warmup(imgsz=(1 if pt or model.triton else bs, 3, *imgsz))  # warmup
    seen, windows, dt = 0, [], (Profile(device=device), Profile(device=device), Profile(device=device))
    for path, im, im0s, vid_cap, s in dataset:
        # ------------------------
        # 预处理：集中到 preprocess() 函数内（便于移植）
        # 说明：dataset 已经对原始图片做了 letterbox/resize/transpose 等操作，
        #       这里我们以 dataset 返回的 im（通常为 CHW numpy）为输入，并在 preprocess 中
        #       将其转换为 torch.Tensor, 移动到 device, 做 dtype 转换与归一化。
        # ------------------------
        with dt[0]:
            # 将 dataloader 返回的 numpy 图像转换为模型输入 tensor
            im = preprocess(im, device=model.device, fp16=model.fp16)  # 返回 (B,3,H,W) 的 torch tensor（已 /255）
            # model.xml 场景（多张图片的特殊处理）保持原逻辑
            if model.xml and im.shape[0] > 1:
                ims = torch.chunk(im, im.shape[0], 0)

        # Inference
        with dt[1]:
            visualize = increment_path(save_dir / Path(path).stem, mkdir=True) if visualize else False
            if model.xml and im.shape[0] > 1:
                pred = None
                for image in ims:
                    if pred is None:
                        pred = model(image, augment=augment, visualize=visualize).unsqueeze(0)
                    else:
                        pred = torch.cat((pred, model(image, augment=augment, visualize=visualize).unsqueeze(0)), dim=0)
                pred = [pred, None]
            else:
                pred = model(im, augment=augment, visualize=visualize)

        # ------------------------
        # 后处理：集中到 postprocess() 函数内（便于移植）
        # - 调用 non_max_suppression (NMS)
        # - 将坐标从模型输入尺度映射回原始图像尺寸 (scale_boxes)
        # 返回值 pred 的格式与原版一致，便于下面的保存/绘制流程保持不变
        # ------------------------
        with dt[2]:
            # im.shape[2:] 是模型输入的 (height, width)
            pred = postprocess(pred, im.shape[2:], im0s, conf_thres, iou_thres, classes, agnostic_nms, max_det)

        # Second-stage classifier (optional)
        # pred = utils.general.apply_classifier(pred, classifier_model, im, im0s)

        # Define the path for the CSV file
        csv_path = save_dir / "predictions.csv"

        # Create or append to the CSV file
        def write_to_csv(image_name, prediction, confidence):
            """Writes prediction data for an image to a CSV file, appending if the file exists."""
            data = {"Image Name": image_name, "Prediction": prediction, "Confidence": confidence}
            file_exists = os.path.isfile(csv_path)
            with open(csv_path, mode="a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=data.keys())
                if not file_exists:
                    writer.writeheader()
                writer.writerow(data)

        # Process predictions
        for i, det in enumerate(pred):  # per image
            seen += 1
            if webcam:  # batch_size >= 1
                p, im0, frame = path[i], im0s[i].copy(), dataset.count
                s += f"{i}: "
            else:
                p, im0, frame = path, im0s.copy(), getattr(dataset, "frame", 0)

            p = Path(p)  # to Path
            save_path = str(save_dir / p.name)  # im.jpg
            txt_path = str(save_dir / "labels" / p.stem) + ("" if dataset.mode == "image" else f"_{frame}")  # im.txt
            s += "{:g}x{:g} ".format(*im.shape[2:])  # print string
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
            imc = im0.copy() if save_crop else im0  # for save_crop
            annotator = Annotator(im0, line_width=line_thickness, example=str(names))
            if len(det):
                # 注意：scale_boxes 已在 postprocess 中完成，这里无需再次缩放
                # det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()  # 已被封装到 postprocess

                # Print results
                for c in det[:, 5].unique():
                    n = (det[:, 5] == c).sum()  # detections per class
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                # Write results
                for *xyxy, conf, cls in reversed(det):
                    c = int(cls)  # integer class
                    label = names[c] if hide_conf else f"{names[c]}"
                    confidence = float(conf)
                    confidence_str = f"{confidence:.2f}"

                    if save_csv:
                        write_to_csv(p.name, label, confidence_str)

                    if save_txt:  # Write to file
                        if save_format == 0:
                            coords = (
                                (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()
                            )  # normalized xywh
                        else:
                            coords = (torch.tensor(xyxy).view(1, 4) / gn).view(-1).tolist()  # xyxy
                        line = (cls, *coords, conf) if save_conf else (cls, *coords)  # label format
                        with open(f"{txt_path}.txt", "a") as f:
                            f.write(("%g " * len(line)).rstrip() % line + "\n")

                    if save_img or save_crop or view_img:  # Add bbox to image
                        c = int(cls)  # integer class
                        label = None if hide_labels else (names[c] if hide_conf else f"{names[c]} {conf:.2f}")
                        annotator.box_label(xyxy, label, color=colors(c, True))
                    if save_crop:
                        save_one_box(xyxy, imc, file=save_dir / "crops" / names[c] / f"{p.stem}.jpg", BGR=True)

            # Stream results
            im0 = annotator.result()
            if view_img:
                if platform.system() == "Linux" and p not in windows:
                    windows.append(p)
                    cv2.namedWindow(str(p), cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # allow window resize (Linux)
                    cv2.resizeWindow(str(p), im0.shape[1], im0.shape[0])
                cv2.imshow(str(p), im0)
                cv2.waitKey(1)  # 1 millisecond

            # Save results (image with detections)
            if save_img:
                if dataset.mode == "image":
                    cv2.imwrite(save_path, im0)
                else:  # 'video' or 'stream'
                    if vid_path[i] != save_path:  # new video
                        vid_path[i] = save_path
                        if isinstance(vid_writer[i], cv2.VideoWriter):
                            vid_writer[i].release()  # release previous video writer
                        if vid_cap:  # video
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:  # stream
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                        save_path = str(Path(save_path).with_suffix(".mp4"))  # force *.mp4 suffix on results videos
                        vid_writer[i] = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    vid_writer[i].write(im0)

        # Print time (inference-only)
        LOGGER.info(f"{s}{'' if len(det) else '(no detections), '}{dt[1].dt * 1e3:.1f}ms")

    # Print results
    t = tuple(x.t / seen * 1e3 for x in dt)  # speeds per image
    LOGGER.info(f"Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {(1, 3, *imgsz)}" % t)
    if save_txt or save_img:
        s = f"\n{len(list(save_dir.glob('labels/*.txt')))} labels saved to {save_dir / 'labels'}" if save_txt else ""
        LOGGER.info(f"Results saved to {colorstr('bold', save_dir)}{s}")
    if update:
        strip_optimizer(weights[0])  # update model (to fix SourceChangeWarning)


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", type=str, default=ROOT / "yolov5s.pt", help="model path or triton URL")
    parser.add_argument("--source", type=str, default=ROOT / "data/images", help="file/dir/URL/glob/screen/0(webcam)")
    parser.add_argument("--data", type=str, default=ROOT / "data/coco128.yaml", help="(optional) dataset.yaml path")
    parser.add_argument("--imgsz", "--img", "--img-size", nargs="+", type=int, default=[640], help="inference size h,w")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=1000, help="maximum detections per image")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--view-img", action="store_true", help="show results")
    parser.add_argument("--save-txt", action="store_true", help="save results to *.txt")
    parser.add_argument(
        "--save-format",
        type=int,
        default=0,
        help="whether to save boxes coordinates in YOLO format or Pascal-VOC format when save-txt is True, 0 for YOLO and 1 for Pascal-VOC",
    )
    parser.add_argument("--save-csv", action="store_true", help="save results in CSV format")
    parser.add_argument("--save-conf", action="store_true", help="save confidences in --save-txt labels")
    parser.add_argument("--save-crop", action="store_true", help="save cropped prediction boxes")
    parser.add_argument("--nosave", action="store_true", help="do not save images/videos")
    parser.add_argument("--classes", nargs="+", type=int, help="filter by class: --classes 0, or --classes 0 2 3")
    parser.add_argument("--agnostic-nms", action="store_true", help="class-agnostic NMS")
    parser.add_argument("--augment", action="store_true", help="augmented inference")
    parser.add_argument("--visualize", action="store_true", help="visualize features")
    parser.add_argument("--update", action="store_true", help="update all models")
    parser.add_argument("--project", default=ROOT / "runs/detect", help="save results to project/name")
    parser.add_argument("--name", default="exp", help="save results to project/name")
    parser.add_argument("--exist-ok", action="store_true", help="existing project/name ok, do not increment")
    parser.add_argument("--line-thickness", default=3, type=int, help="bounding box thickness (pixels)")
    parser.add_argument("--hide-labels", default=False, action="store_true", help="hide labels")
    parser.add_argument("--hide-conf", default=False, action="store_true", help="hide confidences")
    parser.add_argument("--half", action="store_true", help="use FP16 half-precision inference")
    parser.add_argument("--dnn", action="store_true", help="use OpenCV DNN for ONNX inference")
    parser.add_argument("--vid-stride", type=int, default=1, help="video frame-rate stride")
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand
    print_args(vars(opt))
    return opt


def main(opt):
    check_requirements(ROOT / "requirements.txt", exclude=("tensorboard", "thop"))
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
