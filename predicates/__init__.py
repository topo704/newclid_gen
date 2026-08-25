from newclid.predicates.pythagoras import PythagoreanConclusions, PythagoreanPremises
from newclid.predicates.collinearity import Coll as Coll, NColl as NColl
from newclid.predicates.congruence import Cong as Cong
from newclid.predicates.midpoint import MidPoint as MidPoint
from newclid.predicates.parallelism import Para as Para, NPara as NPara
from newclid.predicates.perpendicularity import Perp as Perp, NPerp as NPerp
from newclid.predicates.angle_bisector import AngleBisector as AngleBisector

from newclid.predicates.cyclic import Cyclic as Cyclic
from newclid.predicates.circumcenter import Circumcenter as Circumcenter

from newclid.predicates.equal_angles import EqAngle as EqAngle
from newclid.predicates.equal_ratios import EqRatio as EqRatio, EqRatio3 as EqRatio3

from newclid.predicates.constant_length import (
    ConstantLength as ConstantLength,
    ConstantLengthSquared as ConstantLengthSquared,
    LCompute as LCompute,
)
from newclid.predicates.constant_ratio import (
    ConstantRatio as ConstantRatio,
    ConstantRatioSquared as ConstantRatioSquared,
    RCompute as RCompute,
)
from newclid.predicates.constant_angle import (
    ConstantAngle as ConstantAngle,
    ACompute as ACompute,
)
from newclid.predicates.three_point_angle import (
    Angle3Const as Angle3Const,
    Angle3Value as Angle3Value,
    Angle3Eq as Angle3Eq,
    Angle3Supp as Angle3Supp,
    Angle3Compute as Angle3Compute,
)
from newclid.predicates.constant_area import (
    AreaConstant as AreaConstant,
    SCompute as SCompute,
    SComputeAffine as SComputeAffine,
)
from newclid.predicates.constant_perimeter import (
    PerimeterConstant as PerimeterConstant,
    PCompute as PCompute,
)
from newclid.predicates.circle_metrics import (
    RadiusConstant as RadiusConstant,
    RadiusCompute as RadiusCompute,
    CircumferenceConstant as CircumferenceConstant,
    CircumferenceCompute as CircumferenceCompute,
    ArcMeasureConstant as ArcMeasureConstant,
    ArcMeasureCompute as ArcMeasureCompute,
    ArcLengthConstant as ArcLengthConstant,
    ArcLengthCompute as ArcLengthCompute,
)
from newclid.predicates.affine_metric import (
    LengthAffine as LengthAffine,
    Angle3Affine as Angle3Affine,
    Area3Affine as Area3Affine,
)
from newclid.predicates.triangle_area_relations import (
    TriangleEqualArea as TriangleEqualArea,
    TriangleAreaRatio as TriangleAreaRatio,
)
from newclid.predicates.derived_area_relations import (
    MidpointEqualArea as MidpointEqualArea,
    MidpointSplitArea as MidpointSplitArea,
    TriangleSplitArea as TriangleSplitArea,
)
from newclid.predicates.trig_constants import (
    CosConst as CosConst,
    SinConst as SinConst,
    TanConst as TanConst,
    CosCompute as CosCompute,
    SinCompute as SinCompute,
    TanCompute as TanCompute,
)
from newclid.predicates.shape import Shape as Shape
from newclid.predicates.special_points import Incenter as Incenter, Incenter2 as Incenter2

from newclid.predicates.different import Diff as Diff
from newclid.predicates.sameclock import SameClock as SameClock
from newclid.predicates.sameside import NSameSide as NSameSide, SameSide as SameSide
from newclid.predicates.topology import (
    Between as Between,
    SameRay as SameRay,
    OppRay as OppRay,
    SameSideLine as SameSideLine,
    OppSideLine as OppSideLine,
)
from newclid.predicates.other import Secant, Tangent, ConstLine, EqPoint

from newclid.predicates.triangles_similar import (
    SimtriClock as SimtriClock,
    SimtriReflect as SimtriReflect,
    Similar as Similar,
)
from newclid.predicates.triangles_congruent import (
    ContriClock as ContriClock,
    ContriReflect as ContriReflect,
    Congruent as Congruent,
)
from newclid.predicates.predicate import Predicate as Predicate

SYMBOLIC_PREDICATES = (
    Coll,
    Cong,
    MidPoint,
    AngleBisector,
    Para,
    Perp,
    Cyclic,
    Circumcenter,
    EqAngle,
    EqRatio,
    EqRatio3,
    ConstantLength,
    ConstantLengthSquared,
    ConstantRatio,
    ConstantRatioSquared,
    ConstantAngle,
    Angle3Const,
    Angle3Value,
    Angle3Eq,
    Angle3Supp,
    LengthAffine,
    Angle3Affine,
    Area3Affine,
    AreaConstant,
    PerimeterConstant,
    RadiusConstant,
    CircumferenceConstant,
    ArcMeasureConstant,
    ArcLengthConstant,
    TriangleEqualArea,
    TriangleAreaRatio,
    MidpointEqualArea,
    MidpointSplitArea,
    TriangleSplitArea,
    CosConst,
    SinConst,
    TanConst,
    Shape,
    Incenter,
    Incenter2,
    SimtriClock,
    SimtriReflect,
    Similar,
    ContriClock,
    ContriReflect,
    Congruent,
    Secant,
    Tangent,
    ConstLine,
    EqPoint,
)

NUMERICAL_PREDICATES = (
    Diff,
    NColl,
    NPara,
    NPerp,
    Between,
    SameSide,
    NSameSide,
    SameClock,
    SameRay,
    OppRay,
    SameSideLine,
    OppSideLine,
)

INTEGRATED_PREDICATES = (PythagoreanPremises, PythagoreanConclusions)
COMPUTE = (
    ACompute,
    Angle3Compute,
    RCompute,
    LCompute,
    SCompute,
    SComputeAffine,
    PCompute,
    RadiusCompute,
    CircumferenceCompute,
    ArcMeasureCompute,
    ArcLengthCompute,
    CosCompute,
    SinCompute,
    TanCompute,
)

PREDICATES = (
    SYMBOLIC_PREDICATES + NUMERICAL_PREDICATES + INTEGRATED_PREDICATES + COMPUTE
)

NAME_TO_PREDICATE = {predicate.NAME: predicate for predicate in PREDICATES}
