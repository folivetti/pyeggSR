"""Observed image-expression rewrite rules.

All rules are one-way normalizations. They intentionally avoid commutativity
and associativity rewrites, which create equal-size alternatives and can grow
this e-graph. Parameters remain external to the AST; see the caveat below.
"""

from db import Pattern
from expr import (
    BitwiseAnd,
    BitwiseNot,
    BitwiseOr,
    Canny,
    Close,
    Dilate,
    Erode,
    FillHoles,
    Max,
    Min,
    MorphBlackHat,
    MorphGradient,
    MorphTopHat,
    Open,
    RemoveSmallHoles,
    RemoveSmallObjects,
    Sharpen,
    Square,
    SquareRoot,
    Threshold,
    ThresholdAt1,
    ThresholdOtsu,
    BinaryInRange,
)


# Every variable below is a subtree pattern variable. The parameter caveat:
# evaluate_egraph passes a shared external parameter list (and ContourArea
# uniquely slices it), so rules are only admitted when they preserve subtree
# occurrence count and evaluation order.

# Rule: uint8 bitwise involution, no border dependency. Stage 1: 1,280
# test contexts, max diff 0; Stage 4 randomized subtrees/real images pass.
INVOLUTION_RULES = [
    Pattern(BitwiseNot(BitwiseNot("x")), "x"),
]

# Parameterized rules below use the same external prefix at both nodes; Open,
# Close use OpenCV's default morphology borders and component operators use
# skimage defaults. Each preserves one evaluation of x.
IDEMPOTENCE_RULES = [
    # Same threshold context; Stage 1: 1,280 contexts, max diff 0.
    Pattern(Threshold(Threshold("x")), Threshold("x")),
    # Flat-kernel OpenCV idempotence; Stage 1: 1,280 contexts per rule.
    Pattern(Open(Open("x")), Open("x")),
    Pattern(Close(Close("x")), Close("x")),
    # Contour-based fill idempotence; Stage 1: 1,280 contexts.
    Pattern(FillHoles(FillHoles("x")), FillHoles("x")),
    # skimage binary component filters; Stage 1: 1,280 contexts each.
    Pattern(
        RemoveSmallObjects(RemoveSmallObjects("x")),
        RemoveSmallObjects("x"),
    ),
    Pattern(RemoveSmallHoles(RemoveSmallHoles("x")), RemoveSmallHoles("x")),
]

# Not representable without parameter bindings/arithmetic in Pattern. The
# owner declined that extension, so this category is deliberately empty.
PARAMETER_COMPOSITION_RULES = []

# OpenCV uint8 morphology, default centered anchor and morphology border
# values. All rules preserve one evaluation of x; Stage 1 reports 1,280
# contexts for the equivalent open/close compositions and complement duals.
DUALITY_RULES = [
    # MORPH_OPEN is erosion followed by dilation.
    Pattern(Dilate(Erode("x")), Open("x")),
    # MORPH_CLOSE is dilation followed by erosion.
    Pattern(Erode(Dilate("x")), Close("x")),
    # Grayscale complement duality for flat structuring elements.
    Pattern(BitwiseNot(Dilate(BitwiseNot("x"))), Erode("x")),
    Pattern(BitwiseNot(Erode(BitwiseNot("x"))), Dilate("x")),
    Pattern(BitwiseNot(Close(BitwiseNot("x"))), Open("x")),
    Pattern(BitwiseNot(Open(BitwiseNot("x"))), Close("x")),
    # Complement swaps top-hat and black-hat; same parameter prefix.
    Pattern(MorphBlackHat(BitwiseNot("x")), MorphTopHat("x")),
    # Morphological gradient is complement-invariant.
    Pattern(MorphGradient(BitwiseNot("x")), MorphGradient("x")),
]

# Stage 2: each De Morgan rule passed 60/60 uint8 two-input checks. No border
# dependency; uint8 bitwise complement and elementwise min/max are used.
# Absorption and distribution rules were not included: they repeat subtrees,
# which is unsafe if a matched subtree contains ContourArea (that operator
# consumes the external parameter list).
LATTICE_RULES = [
    # Min(255-x,255-y) = 255-Max(x,y).
    Pattern(
        Min(BitwiseNot("x"), BitwiseNot("y")),
        BitwiseNot(Max("x", "y")),
    ),
    # Max(255-x,255-y) = 255-Min(x,y).
    Pattern(
        Max(BitwiseNot("x"), BitwiseNot("y")),
        BitwiseNot(Min("x", "y")),
    ),
    # Bitwise De Morgan; each operand is evaluated once and in order.
    Pattern(
        BitwiseOr(BitwiseNot("x"), BitwiseNot("y")),
        BitwiseNot(BitwiseAnd("x", "y")),
    ),
    # Bitwise De Morgan; each operand is evaluated once and in order.
    Pattern(
        BitwiseAnd(BitwiseNot("x"), BitwiseNot("y")),
        BitwiseNot(BitwiseOr("x", "y")),
    ),
]

# Stage 1 exact candidates on grayscale uint8, each with 1,280 tested
# contexts; Stage 4 random-subtree validation is in pytest output.
BINARY_ALGEBRA_RULES = [
    # Both threshold operators dispatch to the same function (Stage 1: 1,280).
    Pattern(ThresholdAt1("x"), Threshold("x")),
    # BinaryInRange returns 0/255; Otsu+TOZERO preserves it (Stage 1).
    Pattern(ThresholdOtsu(BinaryInRange("x")), BinaryInRange("x")),
    # For CGP's legal parameter range 0..254, thresholding a 0/255 mask
    # preserves it (Stage 1); uint8 output, same external parameter context.
    Pattern(Threshold(BinaryInRange("x")), BinaryInRange("x")),
    Pattern(ThresholdAt1(BinaryInRange("x")), BinaryInRange("x")),
    # Square/sqrt preserve binary uint8 values; BinaryInRange establishes the
    # required 0/255 domain without a guard.
    Pattern(Square(BinaryInRange("x")), BinaryInRange("x")),
    Pattern(SquareRoot(BinaryInRange("x")), BinaryInRange("x")),
    # The fixed sharpen kernel saturates BinaryInRange's 0/255 output back to
    # itself; OpenCV's default filter border is used.
    Pattern(Sharpen(BinaryInRange("x")), BinaryInRange("x")),
]

# No exact commutation rule is enabled. Reordering can change which external
# parameter suffix reaches a later sibling when a subtree contains ContourArea.
COMMUTATION_RULES = []

# Canny uint8 gradient output is complement-invariant; x is evaluated once.
# Stage 1: 1,280 contexts, max diff 0; Stage 2: 60/60 across four thresholds.
INVARIANCE_RULES = [
    Pattern(Canny(BitwiseNot("x")), Canny("x")),
]

EXACT_RULES = (
    INVOLUTION_RULES
    + IDEMPOTENCE_RULES
    + DUALITY_RULES
    + LATTICE_RULES
    + BINARY_ALGEBRA_RULES
    + INVARIANCE_RULES
)

# Stage 1/2 found some identities only on binary *values*. They cannot safely
# be installed as unguarded e-graph patterns: even a binary source image can
# pass through a grayscale-valued operator before matching x. With no domain
# analysis/guard (and no approved format extension), none is enabled.
BINARY_ONLY_RULES = []

# No approximate rule has been validated.
APPROX_RULES = []

RULE_CATEGORIES = {
    "involution": INVOLUTION_RULES,
    "idempotence": IDEMPOTENCE_RULES,
    "parameter_composition": PARAMETER_COMPOSITION_RULES,
    "duality": DUALITY_RULES,
    "lattice": LATTICE_RULES,
    "binary_algebra": BINARY_ALGEBRA_RULES,
    "commutation": COMMUTATION_RULES,
    "invariance": INVARIANCE_RULES,
}
