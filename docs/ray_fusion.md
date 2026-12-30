# Paired position from calibrated camera rays

`lab.ray_fusion.fuse_rays(cameras, views, ground=-2.2)` takes two dictionaries keyed by `"6"` and `"7"`. Each camera is a calibrated `Camera`. Each corresponding view is a list of already accepted boxes with unique `id`, pixel corners `box = [left, top, right, bottom]`, `coco` and `score`. Use the same frame in both views and a supported ground elevation in metres.

The function calls the existing centre projection and matcher. The result retains the control's ordering, `members`, `kind`, `score`, original plane `disagreement_m` and all singletons. Only paired `xy` can move. Changes to subsequent track associations remain possible.

## Estimate

1. Each plane hit P was obtained by lens inversion and camera rotation. The line from the optical centre through P gives the full world ray. The midpoint of the two plane hits is the control C at nominal centre height h above ground.
2. At each P, differentiate the distorted projection with respect to world position. The two rows of this Jacobian J are normal to the ray since moving along it leaves the pixel unchanged. They retain different horizontal and vertical pixel scales. Divide each row by an assumed centre error of `hypot(2 px, 5% of the corresponding box span)`. Call the scaled matrix N.
3. Solve for a three-dimensional displacement d by least squares. Minimize the sum of squared `N (C + d − P)` over the two cameras plus the squared components of d divided by their respective prior variances. Prior scales are 0.65 m on each horizontal axis and `min(0.45 m, 0.4 h)` vertically. These are engineering assumptions. The control and the ray terms reuse observations, so this penalty provides regularization and cannot establish posterior confidence.
4. Limit the vector length by common scaling so horizontal movement is at most half the existing match gate (1 m) and vertical movement at most half h. Multiply by `sin²(angle) / (sin²(angle) + 0.01)` and `1 / (1 + r² / 9)`, where r² sums the four squared scaled ray residuals from the fit. Fade the correction near each border over 10% of the relevant box span, with a one-pixel minimum fade width. Use the smallest border factor. Return the horizontal coordinates only.

The control stands if nominal heights conflict, either box touches the one-pixel border, squared sine is at most 1e−8, closest line points lie behind either camera or at its origin, or the final estimate lacks positive depth. A nonfinite solution also leaves the control intact.

## Limits and reproduction

Two visible box centres may describe different physical points. Occlusion, clock offsets, shared calibration error and incorrect matches can produce plausible geometry. Pixel weighting is local to the nominal depth. The error scales are uncalibrated and depend on box dimensions. The correction bound limits movement relative to the control, with no guarantee on absolute error.

Run `python -B -m unittest -v tests.test_ray_fusion` from this repository using the tracking environment. The cases use only invented cameras and boxes. They check projection, assignment, error attenuation and tracker input compatibility. An independent evaluation would still need paired and single-view counts, position tails, identity changes and forecast coverage.
