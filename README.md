@app.route(
    "/",
    methods=["GET", "POST"]
)
def index():
    results = []
    total_cells = 0
    total_parasites = 0
    total_images = 0
    if request.method == "POST":
        files = request.files.getlist(
            "images"
        )
        for file in files:
            if not file or not file.filename:
                continue
            total_images += 1
            filename = file.filename
            input_path = os.path.join(
                UPLOAD_DIR,
                filename
            )
            file.save(input_path)
            image = cv2.imread(
                input_path
            )
            if image is None:
                continue
            # Pretraitement
            start_pre = time.perf_counter()
            input_data, scale, pad_x, pad_y = (
                preprocess_image(image)
            )
            end_pre = time.perf_counter()
            preprocessing_ms = (
                end_pre - start_pre
            ) * 1000
            # Inference LiteRT
            start_inf = time.perf_counter()
            interpreter.set_tensor(
                input_index,
                input_data
            )
            interpreter.invoke()
            output = interpreter.get_tensor(
                output_index
            )
            end_inf = time.perf_counter()
            inference_ms = (
                end_inf - start_inf
            ) * 1000
            # Post-traitement
            start_post = time.perf_counter()
            detections = postprocess(
                output,
                image,
                scale,
                pad_x,
                pad_y
            )
            result_image, cells, parasites = (
                draw_detections(
                    image,
                    detections
                )
            )
            end_post = time.perf_counter()
            postprocessing_ms = (
                end_post - start_post
            ) * 1000
            # Temps total
            total_ms = (
                preprocessing_ms
                + inference_ms
                + postprocessing_ms
            )
            fps = (
                1000 / total_ms
                if total_ms > 0
                else 0
            )
            # Encodage
            success, encoded = cv2.imencode(
                ".jpg",
                result_image
            )
            if not success:
                continue
            image_base64 = base64.b64encode(
                encoded
            ).decode("utf-8")
            total_cells += cells
            total_parasites += parasites
            results.append({
                "filename": filename,
                "image": image_base64,
                "cells": cells,
                "parasites": parasites,
                "preprocessing": round(
                    preprocessing_ms,
                    2
                ),
                "inference": round(
                    inference_ms,
                    2
                ),
                "postprocessing": round(
                    postprocessing_ms,
                    2
                ),
                "total": round(
                    total_ms,
                    2
                ),
                "fps": round(
                    fps,
                    2
                )
            })

    if results:
        avg_total = round(
            np.mean([
                r["total"]
                for r in results
            ]),
            2
        )
        avg_fps = round(
            np.mean([
                r["fps"]
                for r in results
            ]),
            2
        )
    else:
        avg_total = 0
        avg_fps = 0
    return render_template_string(
        HTML,
        results=results,
        total_images=total_images,
        total_cells=total_cells,
        total_parasites=total_parasites,
        avg_total=avg_total,
        avg_fps=avg_fps
    )
