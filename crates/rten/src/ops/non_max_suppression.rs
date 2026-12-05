use rten_shape_inference::ops as shape_ops;
use rten_tensor::prelude::*;
use rten_tensor::{NdTensor, NdTensorView};

use crate::buffer_pool::BufferPool;
use crate::infer_shapes::{InferShapes, impl_infer_shapes};
use crate::operator::{
    IntoOpResult, OpError, OpRunContext, Operator, OutputList, OutputType, OutputTypeList,
    OutputTypesContext,
};
use crate::value::{DataType, ValueType};

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum BoxOrder {
    /// Box coordinates are [y1, x1, y2, x2]
    TopLeftBottomRight,

    /// Box coordinates are [center_x, center_y, width, height]
    CenterWidthHeight,
}

/// Return the intersection-over-union of two boxes with `[top, left, bottom,
/// right]` coordinates, or zero if they don't overlap.
fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let area = |[t, l, b, r]: [f32; 4]| (b - t) * (r - l);

    let [a_top, a_left, a_bottom, a_right] = a;
    let [b_top, b_left, b_bottom, b_right] = b;
    let intersection_height = a_bottom.min(b_bottom) - a_top.max(b_top);
    let intersection_width = a_right.min(b_right) - a_left.max(b_left);
    if intersection_height <= 0. || intersection_width <= 0. {
        return 0.;
    }

    let intersection = intersection_height * intersection_width;
    let union = area(a) + area(b) - intersection;
    intersection / union
}

/// Select boxes using greedy non-max suppression.
///
/// `boxes` has shape `[batch, n_boxes, 4]` and `scores` has shape `[batch,
/// n_classes, n_boxes]`. For each batch item and class, boxes are visited in
/// descending score order and a box is selected unless its IoU with an
/// already-selected box exceeds `iou_threshold`.
///
/// Boxes are only considered for a class if their score exceeds
/// `score_threshold`. If `max_output_boxes_per_class` is set, at most that
/// many boxes are selected for each batch item and class.
///
/// Returns a `[n_selected, 3]` tensor of `[batch_index, class_index,
/// box_index]` entries, ordered by batch index, then class index, then
/// descending score.
pub fn non_max_suppression(
    pool: &BufferPool,
    boxes: NdTensorView<f32, 3>,
    scores: NdTensorView<f32, 3>,
    box_order: BoxOrder,
    max_output_boxes_per_class: Option<i32>,
    iou_threshold: f32,
    score_threshold: Option<f32>,
) -> Result<NdTensor<i32, 2>, OpError> {
    let [batch, n_boxes, n_coords] = boxes.shape();
    let [scores_batch, n_classes, scores_n_boxes] = scores.shape();

    if n_coords != 4 {
        return Err(OpError::invalid_value(
            "`boxes` last dimension should have size 4",
        ));
    }

    if batch != scores_batch || n_boxes != scores_n_boxes {
        return Err(OpError::incompatible_input_shapes(
            "`boxes` and `scores` have incompatible shapes",
        ));
    }

    let max_boxes_per_class = max_output_boxes_per_class
        .map(|n| n.max(0) as usize)
        .unwrap_or(usize::MAX);
    if max_boxes_per_class == 0 {
        return Ok(NdTensor::zeros([0, 3]));
    }

    let mut selected = Vec::<[i32; 3]>::new();
    let mut batch_boxes = Vec::<[f32; 4]>::with_capacity(n_boxes);
    let mut candidates = Vec::<(usize, f32)>::with_capacity(n_boxes);

    for n in 0..batch {
        batch_boxes.clear();
        batch_boxes.extend((0..n_boxes).map(|b| {
            let [c0, c1, c2, c3] = boxes.slice((n, b)).to_array();
            match box_order {
                BoxOrder::TopLeftBottomRight => [c0.min(c2), c1.min(c3), c0.max(c2), c1.max(c3)],
                BoxOrder::CenterWidthHeight => {
                    let [x, y, w, h] = [c0, c1, c2, c3];
                    [y - h / 2., x - w / 2., y + h / 2., x + w / 2.]
                }
            }
        }));

        for class in 0..n_classes {
            // Keep boxes with scores strictly greater than the threshold. The
            // spec text suggests `>=`, but the ONNX reference implementation
            // and ONNX Runtime use `>`.
            candidates.clear();
            candidates.extend(
                scores
                    .slice((n, class))
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, score)| score_threshold.is_none_or(|t| score > t)),
            );

            // Sort by descending score, then ascending box index. This order
            // determines both which boxes are selected and the output order.
            //
            // The ONNX spec does not specify the output order (see
            // https://github.com/onnx/onnx/issues/4414). However the ONNX
            // reference implementation and ONNX Runtime output each class's
            // boxes in descending score order, as does torchvision's `nms` op. See
            // https://pytorch.org/vision/main/generated/torchvision.ops.nms.html.
            candidates.sort_unstable_by(|(idx_a, score_a), (idx_b, score_b)| {
                score_b.total_cmp(score_a).then(idx_a.cmp(idx_b))
            });

            let class_start = selected.len();
            for &(box_idx, _) in &candidates {
                if selected.len() - class_start >= max_boxes_per_class {
                    break;
                }
                let suppressed = selected[class_start..].iter().any(|&[_, _, other]| {
                    iou(batch_boxes[box_idx], batch_boxes[other as usize]) > iou_threshold
                });
                if !suppressed {
                    selected.push([n as i32, class as i32, box_idx as i32]);
                }
            }
        }
    }

    let mut selected_indices = NdTensor::zeros_in(pool, [selected.len(), 3]);
    for (i, entry) in selected.into_iter().enumerate() {
        selected_indices.slice_mut(i).assign_array(entry);
    }

    Ok(selected_indices)
}

#[derive(Debug)]
pub struct NonMaxSuppression {
    pub box_order: BoxOrder,
}

impl Operator for NonMaxSuppression {
    fn name(&self) -> &str {
        "NonMaxSuppression"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(5)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let boxes = inputs.require_as(0)?;
        let scores = inputs.require_as(1)?;

        let max_output_boxes_per_class = inputs.get_as(2)?;
        let iou_threshold = inputs.get_as(3)?;
        let score_threshold = inputs.get_as(4)?;

        let selected_box_indices = non_max_suppression(
            ctx.pool(),
            boxes,
            scores,
            self.box_order,
            Some(max_output_boxes_per_class.unwrap_or(0)),
            iou_threshold.unwrap_or(0.),
            score_threshold,
        )?;

        selected_box_indices.into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::Fixed(ValueType::Tensor(DataType::Int32))].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(self)
    }
}

impl_infer_shapes!(NonMaxSuppression, _op, shape_ops::NonMaxSuppression);

#[cfg(test)]
mod tests {
    use rten_tensor::NdTensor;
    use rten_tensor::prelude::*;
    use rten_testing::TestCases;

    use crate::buffer_pool::BufferPool;
    use crate::ops::{BoxOrder, OpError, non_max_suppression};

    struct NmsBox {
        tlbr: [f32; 4],
        class: usize,
        score: f32,
    }

    /// Generate `boxes` and `scores` inputs for `non_max_suppression` from
    /// a list of boxes.
    fn gen_boxes_scores(boxes: &[NmsBox], order: BoxOrder) -> (NdTensor<f32, 3>, NdTensor<f32, 3>) {
        let n_classes = boxes
            .iter()
            .map(|b| b.class)
            .max()
            .map(|max_class| max_class + 1)
            .unwrap_or(0);
        let mut out_boxes = NdTensor::zeros([1, boxes.len(), 4]);
        let mut out_scores = NdTensor::zeros([1, n_classes, boxes.len()]);

        for (i, nms_box) in boxes.iter().enumerate() {
            let coords = match order {
                BoxOrder::TopLeftBottomRight => nms_box.tlbr,
                BoxOrder::CenterWidthHeight => {
                    let [t, l, b, r] = nms_box.tlbr;
                    let cx = (l + r) / 2.;
                    let cy = (t + b) / 2.;
                    let w = r - l;
                    let h = b - t;
                    [cx, cy, w, h]
                }
            };
            out_boxes.slice_mut((0, i)).assign_array(coords);
            out_scores[[0, nms_box.class, i]] = nms_box.score;
        }

        (out_boxes, out_scores)
    }

    fn example_boxes(order: BoxOrder) -> (NdTensor<f32, 3>, NdTensor<f32, 3>) {
        let boxes = [
            // Two overlapping boxes. These overlap at a "medium" threshold of
            // 0.5, but not at a very high threshold (eg. 0.99).
            //
            // The left/right coords don't overlap with the top/bottom coords,
            // to catch mistakes if these are mixed up.
            NmsBox {
                tlbr: [0., 20., 20., 40.],
                class: 0,
                score: 0.8,
            },
            NmsBox {
                tlbr: [2., 22., 22., 42.],
                class: 0,
                score: 0.71,
            },
            // Separated box
            NmsBox {
                tlbr: [200., 0., 100., 100.],
                class: 1,
                score: 0.7,
            },
        ];
        gen_boxes_scores(&boxes, order)
    }

    #[test]
    fn test_non_max_suppression() {
        #[derive(Debug)]
        struct Case {
            boxes: NdTensor<f32, 3>,
            scores: NdTensor<f32, 3>,
            box_order: BoxOrder,
            max_output_boxes_per_class: Option<i32>,
            iou_threshold: f32,
            score_threshold: Option<f32>,
            expected: NdTensor<i32, 2>,
        }

        let example = |box_order| {
            let (boxes, scores) = example_boxes(box_order);
            Case {
                boxes,
                scores,
                box_order,
                max_output_boxes_per_class: None,
                iou_threshold: 0.5,
                score_threshold: Some(0.),
                expected: NdTensor::zeros([0, 3]),
            }
        };
        let tlbr = BoxOrder::TopLeftBottomRight;

        let cases = [
            // Overlapping boxes in class 0 are suppressed.
            Case {
                expected: NdTensor::from([[0, 0, 0], [0, 1, 2]]),
                ..example(tlbr)
            },
            // With a high IoU threshold, overlapping boxes are not suppressed.
            Case {
                iou_threshold: 0.99,
                expected: NdTensor::from([[0, 0, 0], [0, 0, 1], [0, 1, 2]]),
                ..example(tlbr)
            },
            // Same as above, with boxes in center-width-height format.
            Case {
                iou_threshold: 0.99,
                expected: NdTensor::from([[0, 0, 0], [0, 0, 1], [0, 1, 2]]),
                ..example(BoxOrder::CenterWidthHeight)
            },
            // Box limit applies to each class.
            Case {
                iou_threshold: 1.0,
                max_output_boxes_per_class: Some(1),
                expected: NdTensor::from([[0, 0, 0], [0, 1, 2]]),
                ..example(tlbr)
            },
            // Only boxes with a score exceeding the threshold are selected.
            Case {
                score_threshold: Some(0.75),
                expected: NdTensor::from([[0, 0, 0]]),
                ..example(tlbr)
            },
            // Identical boxes in different images should not suppress each
            // other.
            Case {
                boxes: NdTensor::from([[[0., 0., 10., 10.]], [[0., 0., 10., 10.]]]),
                scores: NdTensor::from([[[0.9]], [[0.8]]]),
                expected: NdTensor::from([[0, 0, 0], [1, 0, 0]]),
                ..example(tlbr)
            },
            // Box limit should apply to each image separately.
            Case {
                boxes: NdTensor::from([[[0., 0., 10., 10.]], [[20., 20., 30., 30.]]]),
                scores: NdTensor::from([[[0.9]], [[0.8]]]),
                max_output_boxes_per_class: Some(1),
                expected: NdTensor::from([[0, 0, 0], [1, 0, 0]]),
                ..example(tlbr)
            },
            // Boxes are visited in score order. Box 2 suppresses box 0, so box
            // 1, which overlaps box 0 but not box 2, is kept.
            Case {
                boxes: NdTensor::from([[
                    [0., 0., 10., 10.],
                    [0., -5., 10., 5.],
                    [0., 5., 10., 15.],
                ]]),
                scores: NdTensor::from([[[0.5, 0.4, 0.6]]]),
                iou_threshold: 0.3,
                expected: NdTensor::from([[0, 0, 2], [0, 0, 1]]),
                ..example(tlbr)
            },
            // Each class is handled separately, so a box can be selected for
            // multiple classes and boxes in different classes don't suppress
            // each other.
            Case {
                boxes: NdTensor::from([[[0., 0., 10., 10.], [0., 0., 10., 10.]]]),
                scores: NdTensor::from([[[0.9, 0.], [0., 0.8]]]),
                expected: NdTensor::from([[0, 0, 0], [0, 1, 1]]),
                ..example(tlbr)
            },
            // Box coordinates can be any pair of diagonally opposite corners.
            Case {
                boxes: NdTensor::from([[[0., 0., 10., 10.], [10., 10., 0., 0.]]]),
                scores: NdTensor::from([[[0.9, 0.8]]]),
                expected: NdTensor::from([[0, 0, 0]]),
                ..example(tlbr)
            },
        ];

        cases.test_each(|case| {
            let pool = BufferPool::new();
            let selected = non_max_suppression(
                &pool,
                case.boxes.view(),
                case.scores.view(),
                case.box_order,
                case.max_output_boxes_per_class,
                case.iou_threshold,
                case.score_threshold,
            )
            .unwrap();
            assert_eq!(selected, case.expected);
        })
    }

    #[test]
    fn test_non_max_suppression_invalid() {
        let pool = BufferPool::new();
        let apply_nms = |boxes, scores| {
            let iou_threshold = 0.5;
            let score_threshold = Some(0.);
            non_max_suppression(
                &pool,
                boxes,
                scores,
                BoxOrder::TopLeftBottomRight,
                None, // max_output_boxes_per_class
                iou_threshold,
                score_threshold,
            )
        };

        let n_boxes = 10;
        let n_classes = 10;
        let boxes = NdTensor::zeros([1, n_boxes, 4]);
        let scores = NdTensor::zeros([1, n_classes, n_boxes + 1]);

        let result = apply_nms(boxes.view(), scores.view());
        assert_eq!(
            result,
            Err(OpError::incompatible_input_shapes(
                "`boxes` and `scores` have incompatible shapes"
            ))
        );

        let boxes = NdTensor::zeros([1, n_boxes, 3]);
        let scores = NdTensor::zeros([1, n_classes, n_boxes]);
        let result = apply_nms(boxes.view(), scores.view());
        assert_eq!(
            result,
            Err(OpError::invalid_value(
                "`boxes` last dimension should have size 4"
            ))
        );
    }
}
