%% PROJECT 4 - IMAGE PROCESSING (Connected-Component version)
%
% Steps 1-7 (grayscale -> smoothing -> threshold -> gradient/angle ->
% rotation -> crop of the card) are kept IDENTICAL to Project4.m.
%
% Step 8 is rewritten. Instead of the single-seed conditional-dilation
% ("region growing") routine used in Project4.m (function `isolation`),
% the rank and the suit are isolated with a proper two-pass
% connected-component LABELING algorithm built from the 4-/8-connectivity
% fundamentals and resolved with a union-find (disjoint-set) structure.
%
% WHY THE ORIGINAL "isolation" FUNCTION WAS SLOW (SEE Project4.m):
%   1) x_prev is never updated inside the while-loop, so the stopping
%      condition isequal(x_new, x_prev) almost never becomes true -> the
%      loop effectively never terminates.
%   2) `for i = size(I,1)` and `for j = size(I,2)` do NOT sweep the image;
%      they iterate over a single index (the last row/column), so even
%      when the loop does exit, the dilation was computed on the wrong
%      pixels.
%   3) Even bug-free, conditional dilation with a 3x3 structuring element
%      grows a region by only 1 pixel per iteration, re-scanning the WHOLE
%      image every time. For an object with a diameter of D pixels that is
%      O(rows*cols*D) work, compared to the O(rows*cols) single/second
%      pass labeling used below. It also only finds ONE object per seed,
%      so you would need to hand-pick a seed for the rank AND another one
%      for the suit, for every card.
%
% The approach below finds ALL objects in one shot, with no manual seed
% points, and runs in effectively linear time.

clear;
close all;
clc;

%% 1. Call the original image
fprintf('====================================\n');
fprintf('       IMAGE INPUT SELECTION        \n');
fprintf('====================================\n');

fprintf('1. Capture image using webcam\n');
fprintf('2. Load image from file path\n');

option = input('Select an option (1 or 2): ');

% 1.1 select the image source
switch option

    % ----------------------------------------------
    % OPTION 1: WEBCAM
    % ----------------------------------------------
    case 1

        % Initialize webcam
        cam = webcam;

        % Open camera preview
        preview(cam);

        fprintf('\nCamera is ready.\n');
        fprintf('Press ENTER to capture the image...\n');

        pause;  % Wait until the user presses ENTER

        % Capture image
        I = snapshot(cam);

        % Close camera
        closePreview(cam);
        clear cam;

        fprintf('Image captured successfully!\n');

        % Display captured image
        figure;
        imshow(I);
        title('Captured Image');
    case 2

        fprintf('\nEnter the path of your image:\n');

        image_path = input('Image path: ', 's');

        % Check if file exists
        if isfile(image_path)

            % Read image
            I = imread(image_path);

            fprintf('Image loaded successfully!\n');

            % Display image
            figure;
            imshow(I);
            title('Loaded Image');

        else
            error('The specified file does not exist.');
        end

        % ----------------------------------------------
        % INVALID OPTION
        % ----------------------------------------------
    otherwise

        error('Invalid option. Please select 1 or 2.');

end

%% 2. Convert to grayscale if necessary
gray = convert_to_grayscale(I);

figure;
imshow(gray, []);
title('Grayscale Image');

%% 3. Smooth image
I_smooth = smooth_by_integration(gray);

figure;
imshow(I_smooth, []);
title('Smoothed Image');

%% 4. Histogram + threshold of the smoothed image
figure;
histogram(I_smooth(:), 256);
xlabel('Intensity');
ylabel('Frequency');
title('Histogram of Smoothed Image');

[threshold_I, mu_I, sigma_I] = gaussian_threshold(I_smooth);

%% 5. Binary image
binary_image = binary_threshold(I_smooth, threshold_I);

figure;
imshow(binary_image);
title('Binary Image of the Card');

%% 6. Gradient -> dominant edge angle
% ----------------------------------------------------------------------
% ROTATION CORRECTION  (revised by Lavneet Hora)
%
% The gradient-orientation estimate is still computed and reported so the
% two methods can be compared, but it is no longer what gets applied. On
% the eleven provided test images it left up to 36 degrees of residual
% tilt, and a card still tilted inside its bounding box puts a wedge of
% background inside the index-corner crop, which is what made
% Testimage8.jpeg fail outright and Testimage2.jpeg produce a bad rank.
%
% What is applied instead is a minimum-area bounding-box search: a card is
% a rectangle, so the box around it is smallest exactly when its edges are
% parallel to the image axes. Only 0 to 90 degrees needs searching because
% a rectangle repeats every quarter turn, and searching over the rotation
% that is actually applied removes any sign-convention ambiguity.
%
% The card blob is also extracted BEFORE the angle is measured. On
% Testimage1.jpeg the threshold leaves two large bright regions, the card
% at 95122 pixels and a patch of background at 62023, and an angle
% measured over both together is meaningless.
% ----------------------------------------------------------------------
[G, Angle, Gx, Gy] = image_gradient(binary_image);
[theta, theta_deg] = estimate_card_angle(G, Angle);
gradient_estimate  = mod(theta_deg + 90, 180) - 90;

card_mask_full = largest_component_mask(binary_image);
rotation_angle = estimate_angle_min_area(card_mask_full);

rotated_gray = rotate_image(gray, rotation_angle);
rotated_mask = rotate_image(double(card_mask_full), rotation_angle) > 0.5;

% A playing card is taller than it is wide. The search squares the card up
% but cannot tell which of the two 90-degree options it landed on, so add
% the missing quarter turn when the result is lying on its side.
[rows_idx, cols_idx] = find(rotated_mask);
if (max(cols_idx) - min(cols_idx)) > (max(rows_idx) - min(rows_idx))
    rotation_angle = rotation_angle + 90;
    rotated_gray = rotate_image(gray, rotation_angle);
    rotated_mask = rotate_image(double(card_mask_full), rotation_angle) > 0.5;
    [rows_idx, cols_idx] = find(rotated_mask);
end

cropped_image = rotated_gray(min(rows_idx):max(rows_idx), min(cols_idx):max(cols_idx));

fprintf('Gradient-histogram estimate : %.2f degrees\n', gradient_estimate);
fprintf('Minimum-area angle applied  : %.2f degrees\n', rotation_angle);

figure;
subplot(1,3,1); imshow(gray, []);          title('Original Image');
subplot(1,3,2); imshow(card_mask_full);    title('Largest component: the card');
subplot(1,3,3); imshow(cropped_image, []); title(sprintf('Straightened (%.1f deg)', rotation_angle));

figure;
imshow(cropped_image, []);
title('Cropped Card');

%% 8. FAST connected-component analysis to isolate the rank and the suit
%
% ASSUMPTIONS (documented explicitly, as required):
%   A1) The card has already been rotated upright and cropped tightly to
%       its white body (steps 1-7). Any black background pixels have
%       therefore been removed; the only dark pixels left inside the crop
%       are printed ink (rank, suit, pips, etc.).
%   A2) binary_threshold(...) assigns 1 to bright (card paper) pixels and
%       0 to dark (ink) pixels, so the ink glyphs are the BACKGROUND class
%       of binary_card. We invert the corner crop (~binary_card) before
%       labeling so that ink becomes the foreground/object class.
%   A3) Standard playing cards print the rank and suit together in an
%       "index" box in the top-left corner, and, because of the card's
%       180-degree point symmetry, an identical index (upside down) in
%       the bottom-right corner. Our rotation correction only resolves
%       orientation up to 180 degrees (estimate_card_angle works on edge
%       orientation, which repeats every 180 degrees), so we do not know
%       in advance whether the card ended up right-side up or upside
%       down. We therefore test BOTH corners and keep whichever one
%       yields a sensible pair of glyphs.
%   A4) The index box occupies roughly the top-left CORNER_W_RATIO x
%       CORNER_H_RATIO fraction of the card's width/height. These ratios
%       are tunable constants below (typical of poker-sized cards).
%   A5) Inside the index box, the rank glyph is printed above the suit
%       glyph, so once both are isolated, the one with the smaller row
%       coordinate is the rank and the other is the suit.
%   A6) Connected components smaller than a noise floor, larger than the
%       plausible glyph size, or touching the outer edge of the index box
%       (likely to be cut off, or the card's rounded corner) are
%       discarded before picking the rank/suit pair.

binary_card = binary_threshold(cropped_image, threshold_I);

figure;
imshow(binary_card, []);
title('Binary Image of the Cropped Card');

connectivity = 8;   % set to 4 to see the effect of 4- vs 8-connectivity

tic;
[rank_crop, suit_crop, info] = isolate_rank_suit(cropped_image, binary_card, connectivity);
elapsed = toc;

fprintf('\n--- Rank/Suit isolation summary ---\n');
fprintf('Corner used                 : %s\n', info.used_corner);
fprintf('Connectivity requested       : %d-connectivity -> %d raw components\n', ...
    connectivity, info.raw_num_components);
fprintf('Alternate connectivity check  : %d-connectivity -> %d raw components\n', ...
    info.alt_connectivity, info.alt_num_components);
fprintf('Glyph candidates kept         : %d\n', info.num_valid);
fprintf('Rank glyph(s) merged          : %d\n', info.num_rank_glyphs);
fprintf('Elapsed time (labeling+pick)  : %.4f seconds\n\n', elapsed);

% ----------------------------------------------------------------------
% CLASSIFICATION  (added by Lavneet Hora)
%
% The pipeline above isolates the two glyphs but never says what they are.
% Each isolated glyph is normalized onto a 32x32 grid and matched against
% a bank of rendered templates by intersection over union. Only the small
% glyph crops are ever matched, never the whole card, which is what the
% project specification requires.
%
% card_templates.mat holds all 13 ranks and 4 suits rendered in four
% typefaces. It is generated from font outlines, so the same bank is used
% by the MATLAB and Python implementations and the results agree.
% ----------------------------------------------------------------------
T = load('card_templates.mat');
[rank_label, rank_score] = classify_glyph(rank_crop, T.rank_templates, T.rank_labels);
[suit_label, suit_score] = classify_glyph(suit_crop, T.suit_templates, T.suit_labels);

WEAK_MATCH = 0.30;

fprintf('========================================\n');
if isempty(rank_label) || isempty(suit_label)
    fprintf('  COULD NOT READ THE CARD\n');
    fprintf('  The index corner did not yield both a rank and a suit.\n');
else
    fprintf('  DETECTED CARD: %s of %s\n', rank_label, suit_label);
    fprintf('  rank match %.2f   suit match %.2f\n', rank_score, suit_score);
    if min(rank_score, suit_score) < WEAK_MATCH
        fprintf('  WARNING: weak match, treat this reading as unreliable.\n');
    end
end
fprintf('========================================\n\n');

figure;
subplot(1,2,1); imshow(label_to_rgb(info.labels)); title(['Labeled components (' num2str(connectivity) '-conn), ' info.used_corner]);
subplot(1,2,2); imshow(info.ink_mask);              title('Ink mask used for labeling');

figure;
subplot(1,2,1);
if ~isempty(rank_crop), imshow(rank_crop, []); end
title(sprintf('Rank: %s (%.2f)', rank_label, rank_score));

subplot(1,2,2);
if ~isempty(suit_crop), imshow(suit_crop, []); end
title(sprintf('Suit: %s (%.2f)', suit_label, suit_score));


%% ===================== ORIGINAL PIPELINE FUNCTIONS =====================
% (Unchanged from Project4.m - grayscale/smoothing/threshold/gradient/
% rotation/crop. Kept exactly so steps 1-7 behave the same way.)

function gray = convert_to_grayscale(image_array)

    if ndims(image_array) == 2 || size(image_array, 3) == 1
        gray = double(image_array);
    else
        R = double(image_array(:, :, 1));
        G = double(image_array(:, :, 2));
        B = double(image_array(:, :, 3));

        gray = 0.2989 * R + 0.5870 * G + 0.1140 * B;
    end

end

function smoothed = smooth_by_integration(image_array)

    image_array = double(image_array);
    kernel = ones(3, 3) / 9.0;
    smoothed = conv2(image_array, kernel, 'same');

end

function [threshold, mu, sigma] = gaussian_threshold(I)
% Robust bimodal threshold between the (darker) background and the
% (brighter) card paper.
%
% WHY THE OLD "TWO-GAUSSIAN EM FIT SEEDED FROM THE TWO TALLEST BINS"
% FAILED ON REAL PHOTOS: a photographed background (folds, shadows,
% highlights) has a WIDE, MULTI-MODAL histogram, so the 2nd tallest bin
% was usually another bump of the SAME background, and the EM fit
% converged to two background populations (threshold ~125 instead of the
% real valley near 180-210). The background is not Gaussian either, so
% even a correct seed drifts.
%
% FIX (no Gaussian fit):
%   1) find genuine histogram peaks using PROMINENCE,
%   2) tallest peak = background mode,
%   3) card mode = BRIGHTEST peak at least MIN_SEP levels away from it
%      (binary_threshold marks pixels ABOVE the threshold as card),
%   4) threshold = deepest valley between those two peaks.
% If fewer than two peaks resolve, fall back to Otsu's method.
% Only base MATLAB is used (no Signal Processing Toolbox).

    MIN_SEP = 40;
    PROM_FRACTION = 0.002;

    pixels = double(I(:));

    idx = min(max(round(pixels), 0), 255);
    histogram = accumarray(idx + 1, 1, [256 1]);
    histogram = histogram / sum(histogram);

    x = (0:255)';

    smooth_hist = conv(histogram, ones(9,1)/9, 'same');

    peaks = local_peaks(smooth_hist, PROM_FRACTION * max(smooth_hist));

    if numel(peaks) < 2
        [threshold, mu, sigma] = otsu_threshold(histogram);
        return;
    end

    [~, imax] = max(smooth_hist(peaks));
    bg_peak = peaks(imax);

    candidates = peaks(abs(peaks - bg_peak) >= MIN_SEP);
    if isempty(candidates)
        candidates = peaks(peaks ~= bg_peak);
    end
    if isempty(candidates)
        [threshold, mu, sigma] = otsu_threshold(histogram);
        return;
    end

    card_peak = max(candidates);

    lo = min(bg_peak, card_peak);
    hi = max(bg_peak, card_peak);
    [~, imin] = min(smooth_hist(lo:hi));
    threshold = x(lo + imin - 1);

    mu = [x(bg_peak), x(card_peak)];

    below = x <= threshold;
    above = ~below;
    sigma_below = sqrt(sum(histogram(below) .* (x(below) - mu(1)).^2) / (sum(histogram(below)) + eps));
    sigma_above = sqrt(sum(histogram(above) .* (x(above) - mu(2)).^2) / (sum(histogram(above)) + eps));
    sigma = [sigma_below, sigma_above];

end

function peaks = local_peaks(h, min_prominence)
% Local maxima of a 1-D signal whose topographic prominence is at least
% min_prominence (same definition as findpeaks 'MinPeakProminence').

    n = numel(h);
    peaks = [];

    for i = 2:n-1
        if h(i) > h(i-1) && h(i) >= h(i+1)

            left_min = h(i);
            j = i - 1;
            while j >= 1 && h(j) <= h(i)
                left_min = min(left_min, h(j));
                j = j - 1;
            end

            right_min = h(i);
            j = i + 1;
            while j <= n && h(j) <= h(i)
                right_min = min(right_min, h(j));
                j = j + 1;
            end

            prominence = h(i) - max(left_min, right_min);
            if prominence >= min_prominence
                peaks(end+1) = i; %#ok<AGROW>
            end
        end
    end

end

function [threshold, mu, sigma] = otsu_threshold(histogram)
% Otsu's method (maximizes between-class variance); peak-free fallback.

    x = (0:255)';

    cum_w = cumsum(histogram);
    cum_mean = cumsum(histogram .* x);
    total_mean = cum_mean(end);

    w0 = cum_w;
    w1 = 1 - cum_w;
    mu0 = cum_mean ./ (w0 + eps);
    mu1 = (total_mean - cum_mean) ./ (w1 + eps);

    between = w0 .* w1 .* (mu0 - mu1).^2;
    [~, t] = max(between);

    threshold = x(t);
    mu = [mu0(t), mu1(t)];
    sigma = [0, 0];

end

function binary_image = binary_threshold(image_array, threshold)

    image_array = double(image_array);
    [rows, cols] = size(image_array);
    binary_image = zeros(rows, cols);
    binary_image(image_array > threshold) = 1;

end

function [labels, num_components, areas, bbox] = connected_components(BW, connectivity)
% Flood-fill (BFS) connected-component labeling, used only to find the
% single largest blob (the card) during cropping. Already O(rows*cols).

    BW = logical(BW);
    [rows, cols] = size(BW);

    if nargin < 2
        connectivity = 8;
    end

    if connectivity == 8
        neighbors = [-1 -1; -1 0; -1 1;
                      0 -1;         0 1;
                      1 -1;  1 0;   1 1];
    elseif connectivity == 4
        neighbors = [-1 0;
                      0 -1;
                      0 1;
                      1 0];
    else
        error('Connectivity must be either 4 or 8.');
    end

    num_neighbors = size(neighbors, 1);

    labels = zeros(rows, cols);
    num_components = 0;
    areas = [];
    bbox = [];

    for r = 1:rows
        for c = 1:cols

            if BW(r,c) && labels(r,c) == 0

                num_components = num_components + 1;

                queue = zeros(nnz(BW), 2);
                head = 1;
                tail = 1;

                queue(tail,:) = [r,c];
                labels(r,c) = num_components;

                r_min = r; r_max = r;
                c_min = c; c_max = c;
                area = 0;

                while head <= tail

                    current = queue(head,:);
                    head = head + 1;

                    rr = current(1);
                    cc = current(2);

                    area = area + 1;

                    r_min = min(r_min,rr); r_max = max(r_max,rr);
                    c_min = min(c_min,cc); c_max = max(c_max,cc);

                    for k = 1:num_neighbors

                        nr = rr + neighbors(k,1);
                        nc = cc + neighbors(k,2);

                        if nr >= 1 && nr <= rows && nc >= 1 && nc <= cols
                            if BW(nr,nc) && labels(nr,nc) == 0
                                tail = tail + 1;
                                queue(tail,:) = [nr,nc];
                                labels(nr,nc) = num_components;
                            end
                        end
                    end
                end

                areas(num_components,1) = area;
                bbox(num_components,:) = [c_min, r_min, c_max-c_min+1, r_max-r_min+1];

            end
        end
    end

end

function [cropped_image, card_mask, bbox] = crop_largest_component(I, BW)

    [labels, num_components, areas, boxes] = connected_components(BW);

    if num_components == 0
        error('No connected components found.');
    end

    [~, largest_idx] = max(areas);
    bbox = boxes(largest_idx,:);

    x = bbox(1); y = bbox(2); w = bbox(3); h = bbox(4);

    cropped_image = I(y:y+h-1, x:x+w-1);
    card_mask = labels(y:y+h-1, x:x+w-1) == largest_idx;

end

function [G, Angle, Gx, Gy] = image_gradient(image_array)

    image_array = double(image_array);

    Kx = [-1  0  1; -2  0  2; -1  0  1];
    Ky = [-1 -2 -1;  0  0  0;  1  2  1];

    padded_image = symmetric_padding(image_array);

    Gx = conv2(padded_image, Kx, 'valid');
    Gy = conv2(padded_image, Ky, 'valid');

    G = sqrt(Gx.^2 + Gy.^2);
    Angle = atan2(Gy, Gx);

end

function padded = symmetric_padding(I)

    [rows, cols] = size(I);
    padded = zeros(rows+2, cols+2);

    padded(2:end-1, 2:end-1) = I;
    padded(1, 2:end-1) = I(1,:);
    padded(end, 2:end-1) = I(end,:);
    padded(2:end-1, 1) = I(:,1);
    padded(2:end-1, end) = I(:,end);

    padded(1,1) = I(1,1);
    padded(1,end) = I(1,end);
    padded(end,1) = I(end,1);
    padded(end,end) = I(end,end);

end

function [theta, theta_deg] = estimate_card_angle(G, Angle)

    angle_deg = Angle * 180/pi;
    edge_angle = mod(angle_deg, 180);

    weights = G(:);
    edge_angle = edge_angle(:);

    valid = weights > 0.1 * max(weights);
    edge_angle = edge_angle(valid);
    weights = weights(valid);

    histogram = zeros(180,1);
    for i = 1:length(edge_angle)
        bin = floor(edge_angle(i)) + 1;
        bin = min(bin,180);
        histogram(bin) = histogram(bin) + weights(i);
    end

    [~, idx] = max(histogram);
    theta_deg = idx - 0.5;
    theta = theta_deg * pi/180;

end

function rotated = rotate_image(I, angle_deg)

    original_class = class(I);
    I = double(I);

    theta = angle_deg * pi/180;
    [rows, cols] = size(I);

    new_rows = ceil(abs(rows*cos(theta)) + abs(cols*sin(theta)));
    new_cols = ceil(abs(cols*cos(theta)) + abs(rows*sin(theta)));

    cx = (cols+1)/2;
    cy = (rows+1)/2;
    new_cx = (new_cols+1)/2;
    new_cy = (new_rows+1)/2;

    [X,Y] = meshgrid(1:new_cols,1:new_rows);

    X_shift = X-new_cx;
    Y_shift = Y-new_cy;

    X_original = cos(theta)*X_shift + sin(theta)*Y_shift + cx;
    Y_original = -sin(theta)*X_shift + cos(theta)*Y_shift + cy;

    rotated = interp2(I,X_original,Y_original,'linear',0);

    if isinteger(cast(0,original_class))
        rotated = cast(rotated,original_class);
    end

end


%% ===================== FAST CONNECTED-COMPONENT LABELING =====================
%
% CONCEPTS USED
% -------------
% 4-connectivity: two foreground pixels belong to the same object only if
%   they share an edge (North/South/East/West neighbors).
% 8-connectivity: two foreground pixels belong to the same object if they
%   share an edge OR a corner (the 4-connectivity neighbors plus the four
%   diagonal neighbors). 8-connectivity merges diagonally-touching ink
%   strokes that 4-connectivity would report as separate objects (this
%   matters for cursive/curved glyphs like suit symbols).
%
% TWO-PASS RASTER LABELING (the classic, fast alternative to flood fill or
% to iterative morphological reconstruction):
%   Pass 1 scans the image once, top-to-bottom / left-to-right. For every
%   foreground pixel it only looks at neighbors that have ALREADY been
%   visited in that scan order ("causal" neighbors: North, West, and for
%   8-connectivity also North-West and North-East):
%     - no labeled causal neighbor  -> start a brand-new provisional label
%     - one or more labeled causal neighbors -> reuse the smallest one,
%       and record that all the neighbor labels seen are equivalent
%       (they are the same physical object, just discovered under
%       different provisional numbers, e.g. the two arms of a "U" shape).
%   Equivalences are resolved with a UNION-FIND (disjoint-set) structure:
%     - find(x) walks parent pointers to the representative ("root") of
%       x's equivalence class, compressing the path it walked so future
%       look-ups are O(1).
%     - union(a,b) attaches the smaller-rank tree under the larger one
%       ("union by rank") to keep the trees shallow.
%     Both operations are amortized O(alpha(N)) (inverse Ackermann),
%     i.e. essentially constant time.
%   Pass 2 simply replaces every provisional label with the canonical
%   (root) label of its equivalence class - a single vectorized indexing
%   operation.
%
% COMPLEXITY: Pass 1 is O(rows*cols). Resolving equivalences is O(next_
% label * alpha(N)). Pass 2 and the statistics pass are both vectorized
% O(rows*cols). The whole thing is therefore linear in the number of
% pixels and performed ONCE, regardless of how large or how many objects
% are present - unlike the original conditional-dilation code, whose cost
% grew with the number of iterations (roughly the diameter of the largest
% object) AND which required one manually chosen seed pixel per object.

function [labels, num_components, stats] = label_components(BW, connectivity)

    if nargin < 2
        connectivity = 8;
    end
    if connectivity ~= 4 && connectivity ~= 8
        error('connectivity must be 4 or 8.');
    end

    BW = logical(BW);
    [rows, cols] = size(BW);

    provisional = zeros(rows, cols);

    % Upper bound on how many provisional labels we could ever need: one
    % per foreground pixel. Preallocating avoids the costly, repeated
    % array growth ( parent(end+1) = ... ) that slows MATLAB loops down.
    max_labels = nnz(BW) + 1;
    parent  = zeros(max_labels, 1);
    rank_uf = zeros(max_labels, 1);
    next_label = 0;

    neighbor_labels = zeros(1,4);

    % --- Pass 1: provisional labeling using only causal neighbors -------
    for r = 1:rows
        for c = 1:cols

            if ~BW(r,c)
                continue;
            end

            n_found = 0;

            % North
            if r > 1 && provisional(r-1, c) > 0
                n_found = n_found + 1;
                neighbor_labels(n_found) = provisional(r-1, c);
            end

            % West
            if c > 1 && provisional(r, c-1) > 0
                n_found = n_found + 1;
                neighbor_labels(n_found) = provisional(r, c-1);
            end

            if connectivity == 8
                % North-West
                if r > 1 && c > 1 && provisional(r-1, c-1) > 0
                    n_found = n_found + 1;
                    neighbor_labels(n_found) = provisional(r-1, c-1);
                end
                % North-East
                if r > 1 && c < cols && provisional(r-1, c+1) > 0
                    n_found = n_found + 1;
                    neighbor_labels(n_found) = provisional(r-1, c+1);
                end
            end

            if n_found == 0
                next_label = next_label + 1;
                parent(next_label) = next_label;
                rank_uf(next_label) = 0;
                provisional(r,c) = next_label;
            else
                min_label = min(neighbor_labels(1:n_found));
                provisional(r,c) = min_label;

                for k = 1:n_found
                    [parent, rank_uf] = uf_union(parent, rank_uf, min_label, neighbor_labels(k));
                end
            end

        end
    end

    if next_label == 0
        labels = zeros(rows, cols);
        num_components = 0;
        stats = component_stats(labels, 0);
        return;
    end

    % --- Resolve every provisional label to its equivalence-class root --
    roots = zeros(next_label, 1);
    for L = 1:next_label
        [roots(L), parent] = uf_find(parent, L);
    end

    % Compact arbitrary root ids into 1..num_components
    [~, ~, remap] = unique(roots);
    num_components = max(remap);

    % --- Pass 2: vectorized relabeling -----------------------------------
    labels = zeros(rows, cols);
    fg = provisional > 0;
    labels(fg) = remap(provisional(fg));

    stats = component_stats(labels, num_components);

end

function [root, parent] = uf_find(parent, x)
% Iterative find with path compression (no recursion -> no call overhead,
% no risk of exceeding MATLAB's recursion limit on long chains).

    root = x;
    while parent(root) ~= root
        root = parent(root);
    end

    while parent(x) ~= root
        next_node = parent(x);
        parent(x) = root;
        x = next_node;
    end

end

function [parent, rank_uf] = uf_union(parent, rank_uf, a, b)
% Union by rank: attach the shallower tree under the deeper one so that
% tree height (and therefore find() cost) stays logarithmic even before
% path compression kicks in.

    [ra, parent] = uf_find(parent, a);
    [rb, parent] = uf_find(parent, b);

    if ra == rb
        return;
    end

    if rank_uf(ra) < rank_uf(rb)
        parent(ra) = rb;
    elseif rank_uf(ra) > rank_uf(rb)
        parent(rb) = ra;
    else
        parent(rb) = ra;
        rank_uf(ra) = rank_uf(ra) + 1;
    end

end

function stats = component_stats(labels, num_components)
% Area / bounding box / centroid for every label, computed with
% accumarray so the whole pass is vectorized (O(rows*cols), no explicit
% per-pixel loop).

    if num_components == 0
        stats = struct('Area', {}, 'BoundingBox', {}, 'Centroid', {});
        return;
    end

    [rows, cols] = size(labels);
    [R, C] = ndgrid(1:rows, 1:cols);

    idx = labels(:);
    valid = idx > 0;

    idx = idx(valid);
    Rv = R(valid);
    Cv = C(valid);

    areas = accumarray(idx, 1, [num_components, 1]);
    r_min = accumarray(idx, Rv, [num_components, 1], @min, rows+1);
    r_max = accumarray(idx, Rv, [num_components, 1], @max, 0);
    c_min = accumarray(idx, Cv, [num_components, 1], @min, cols+1);
    c_max = accumarray(idx, Cv, [num_components, 1], @max, 0);
    r_sum = accumarray(idx, Rv, [num_components, 1]);
    c_sum = accumarray(idx, Cv, [num_components, 1]);

    stats = struct([]);
    for n = 1:num_components
        stats(n).Area = areas(n);
        stats(n).BoundingBox = [c_min(n), r_min(n), c_max(n)-c_min(n)+1, r_max(n)-r_min(n)+1]; % [x,y,w,h]
        stats(n).Centroid = [c_sum(n)/areas(n), r_sum(n)/areas(n)]; % [x,y]
    end

end

function rgb = label_to_rgb(labels)
% Small helper (not part of the detection algorithm) to visualize
% distinct components with distinct colors.

    palette = [ 0.90 0.10 0.10;
                0.10 0.70 0.90;
                0.95 0.80 0.10;
                0.20 0.80 0.20;
                0.70 0.20 0.90;
                0.95 0.45 0.10;
                0.10 0.40 0.90;
                0.60 0.60 0.60 ];

    [rows, cols] = size(labels);
    rgb = zeros(rows, cols, 3);

    num = max(labels(:));
    if num == 0
        return;
    end

    for n = 1:num
        color = palette(mod(n-1, size(palette,1)) + 1, :);
        mask = labels == n;
        for ch = 1:3
            channel = rgb(:,:,ch);
            channel(mask) = color(ch);
            rgb(:,:,ch) = channel;
        end
    end

end

function patch = crop_component(gray_img, st, pad)
% Crops the grayscale patch corresponding to one component's bounding
% box, with a small margin ("pad" pixels) kept within image bounds.

    [rows, cols] = size(gray_img);
    bb = st.BoundingBox; % [x, y, w, h]

    r1 = max(1, bb(2)-pad);
    r2 = min(rows, bb(2)+bb(4)-1+pad);
    c1 = max(1, bb(1)-pad);
    c2 = min(cols, bb(1)+bb(3)-1+pad);

    patch = gray_img(r1:r2, c1:c2);

end

function patch = crop_component_union(gray_img, stats_list, pad)
% Crops the grayscale patch covering the union bounding box of one or
% more components (used for multi-glyph ranks such as "10").

    [rows, cols] = size(gray_img);
    bbs = vertcat(stats_list.BoundingBox); % rows of [x y w h]

    x1 = min(bbs(:,1));
    y1 = min(bbs(:,2));
    x2 = max(bbs(:,1) + bbs(:,3) - 1);
    y2 = max(bbs(:,2) + bbs(:,4) - 1);

    patch = gray_img(max(1,y1-pad):min(rows,y2+pad), max(1,x1-pad):min(cols,x2+pad));

end

function [rank_crop, suit_crop, info] = isolate_rank_suit(gray_card, binary_card, connectivity)
% Locates the rank and suit glyphs in the card's index corner using fast
% connected-component labeling (see assumptions A1-A6 in the main
% script).

    [rows, cols] = size(binary_card);

    % --- A4: index-box size as a fraction of the card -------------------
    CORNER_W_RATIO = 0.28;
    CORNER_H_RATIO = 0.38;
    OUTER_MARGIN = 3;          % left/top: card edge side
    INNER_MARGIN = 1;          % right/bottom: ROI cut side
    MIN_GLYPH_THICKNESS = 8;   % rejects thin index-box border fragments
    MAX_GLYPH_ASPECT    = 6.0; % rejects long index-box border fragments
    ALIGN_TOLERANCE     = 1.2; % how far off the suit's centre a rank glyph may sit

    corner_w = max(10, round(CORNER_W_RATIO * cols));
    corner_h = max(10, round(CORNER_H_RATIO * rows));

    % --- A3: try both diagonal corners (180-degree ambiguity) ----------
    tl_binary = binary_card(1:corner_h, 1:corner_w);
    tl_gray   = gray_card(1:corner_h, 1:corner_w);

    br_binary = flipud(fliplr(binary_card(rows-corner_h+1:rows, cols-corner_w+1:cols)));
    br_gray   = flipud(fliplr(gray_card(rows-corner_h+1:rows, cols-corner_w+1:cols)));

    candidates(1).binary = tl_binary; candidates(1).gray = tl_gray; candidates(1).name = 'top-left';
    candidates(2).binary = br_binary; candidates(2).gray = br_gray; candidates(2).name = 'bottom-right';

    % --- A6: plausible glyph size, noise floor --------------------------
    min_area = max(8, round(0.0015 * corner_w * corner_h));
    max_area = round(0.12 * corner_w * corner_h);

    best_score = -1;
    best_k = 1;
    best_valid_idx = [];
    best_labels = zeros(corner_h, corner_w);
    best_stats = struct([]);
    best_gray = candidates(1).gray;
    best_ink_mask = false(corner_h, corner_w);
    raw_num_components = zeros(1,2);

    for k = 1:numel(candidates)

        % --- A2: invert so dark ink becomes the foreground object ------
        ink_mask = ~logical(candidates(k).binary);

        % Opening (3x3) severs JPEG-blur bridges between glyphs and the
        % printed index-box border without shrinking the glyphs.
        % 3x3 opening. Written out with base MATLAB rather than
        % imdilate/imerode, which need the Image Processing Toolbox and
        % made the script fail on a machine where that toolbox is not
        % installed.
        ink_mask = dilate3(erode3(ink_mask));

        [labels_k, num_k, stats_k] = label_components(ink_mask, connectivity);
        raw_num_components(k) = num_k;

        keep = false(num_k,1);
        for n = 1:num_k
            bb = stats_k(n).BoundingBox; % [x,y,w,h]
            touches_border = (bb(1) <= OUTER_MARGIN) || (bb(2) <= OUTER_MARGIN) || ...
                             (bb(1)+bb(3)-1 >= corner_w - INNER_MARGIN + 1) || ...
                             (bb(2)+bb(4)-1 >= corner_h - INNER_MARGIN + 1);
            too_thin = min(bb(3), bb(4)) < MIN_GLYPH_THICKNESS;
            % A fragment of the printed index-box border is a long thin
            % line. It survives the thickness test but no printed glyph is
            % that elongated, so the aspect ratio rejects it.
            too_long = max(bb(3), bb(4)) > MAX_GLYPH_ASPECT * min(bb(3), bb(4));

            if stats_k(n).Area >= min_area && stats_k(n).Area <= max_area && ...
                    ~touches_border && ~too_thin && ~too_long
                keep(n) = true;
            end
        end

        valid_idx = find(keep);
        score = numel(valid_idx);

        if score > best_score
            best_score = score;
            best_k = k;
            best_valid_idx = valid_idx;
            best_labels = labels_k;
            best_stats = stats_k;
            best_gray = candidates(k).gray;
            best_ink_mask = ink_mask;
        end
    end

    used_corner = candidates(best_k).name;

    if best_score < 2
        warning('isolate_rank_suit:fewComponents', ...
            'Only %d plausible glyph(s) found in the %s corner; returning best guess.', ...
            best_score, used_corner);
    end

    % --- A5: bottommost valid glyph = suit; all others = rank ----------
    % A rank such as "10" is two components ("1" and "0"), so every glyph
    % above the suit is merged into one rank bounding box.
    pad = 2;
    rank_crop = [];
    suit_crop = [];
    num_rank_glyphs = 0;

    if ~isempty(best_valid_idx)
        tops = arrayfun(@(i) best_stats(i).BoundingBox(2), best_valid_idx);
        [~, suit_pos] = max(tops);
        suit_idx = best_valid_idx(suit_pos);

        % The rank and the suit are printed as a vertical stack in the
        % index, so a real rank glyph sits roughly above the suit. Anything
        % far to the side is part of the index-box border or a pip bleeding
        % in from the card face, and merging it into the rank ruins the crop.
        suit_box    = best_stats(suit_idx).BoundingBox;
        suit_centre = suit_box(1) + suit_box(3) / 2;
        max_offset  = ALIGN_TOLERANCE * suit_box(3);

        others   = best_valid_idx(setdiff(1:numel(best_valid_idx), suit_pos));
        rank_idx = [];
        for m = 1:numel(others)
            box = best_stats(others(m)).BoundingBox;
            if abs((box(1) + box(3) / 2) - suit_centre) <= max_offset
                rank_idx(end+1) = others(m); %#ok<AGROW>
            end
        end

        if isempty(rank_idx)
            % single glyph found: report it as the rank
            rank_crop = crop_component_union(best_gray, best_stats(suit_idx), pad);
            num_rank_glyphs = 1;
        else
            rank_crop = crop_component_union(best_gray, best_stats(rank_idx), pad);
            suit_crop = crop_component_union(best_gray, best_stats(suit_idx), pad);
            num_rank_glyphs = numel(rank_idx);
        end
    end

    % --- 4- vs 8-connectivity comparison on the winning corner ----------
    alt_connectivity = setdiff([4 8], connectivity);
    [~, alt_num, ~] = label_components(best_ink_mask, alt_connectivity);

    info.used_corner = used_corner;
    info.connectivity = connectivity;
    info.raw_num_components = raw_num_components(best_k);
    info.alt_connectivity = alt_connectivity;
    info.alt_num_components = alt_num;
    info.num_valid = best_score;
    info.num_rank_glyphs = num_rank_glyphs;
    info.labels = best_labels;
    info.stats = best_stats;
    info.ink_mask = best_ink_mask;

end


%% ===================== ADDITIONS BY LAVNEET HORA =====================

function mask = largest_component_mask(BW)
% Boolean mask of the single largest bright blob: the card.
%
% Isolating the card before the angle is measured matters. On
% Testimage1.jpeg the thresholded image holds a second blob of 62023
% pixels (a bright patch of background) next to the card's 95122, and an
% angle measured over both together is meaningless.

    [labels, num_components, areas, ~] = connected_components(BW, 8);

    if num_components == 0
        error('No connected components found in the binary image.');
    end

    [~, largest_idx] = max(areas);
    mask = (labels == largest_idx);

end

function best_angle = estimate_angle_min_area(mask)
% Rotation that squares the card up, found by minimising its bounding box.
%
% A card is a rectangle, so the box drawn around it is smallest exactly
% when its edges are parallel to the image axes. Only 0 to 90 degrees is
% searched because a rectangle repeats every quarter turn.

    COARSE_STEP = 1.0;
    FINE_STEP   = 0.1;
    SEARCH_SIZE = 400;

    % The angle does not need full resolution, and rotating a full-size
    % mask once per candidate angle is wasteful. Subsampling to roughly
    % 400 px on the long side was measured to move the answer by at most
    % 0.7 degrees, against tilt errors of 14 to 36 degrees that this
    % search exists to remove.
    step = max(1, floor(max(size(mask)) / SEARCH_SIZE));
    search_mask = mask(1:step:end, 1:step:end);

    best_angle = 0;
    best_area  = Inf;

    for angle = 0:COARSE_STEP:(90 - COARSE_STEP)
        area = bounding_box_area(search_mask, angle);
        if area < best_area
            best_area  = area;
            best_angle = angle;
        end
    end

    for angle = (best_angle - COARSE_STEP):FINE_STEP:(best_angle + COARSE_STEP)
        area = bounding_box_area(search_mask, angle);
        if area < best_area
            best_area  = area;
            best_angle = angle;
        end
    end

end

function area = bounding_box_area(mask, angle_deg)
% Area of the bounding box around the mask after rotating it.

    turned = rotate_image(double(mask), angle_deg) > 0.5;
    [r, c] = find(turned);

    if isempty(r)
        area = Inf;
    else
        area = (max(r) - min(r) + 1) * (max(c) - min(c) + 1);
    end

end

function out = tight_crop_mask(mask)
% Trim a boolean mask to its bounding box.

    [r, c] = find(mask);

    if isempty(r)
        out = [];
    else
        out = mask(min(r):max(r), min(c):max(c));
    end

end

function grid_mask = normalize_glyph(mask, grid)
% Resample a tight ink mask onto a fixed square grid.
%
% Stretching to a square deliberately discards aspect ratio. Keeping it
% was measured to be worse: it rescues narrow glyphs such as 'J' but then
% confuses the wide '10' with '8'. interp2 is used because imresize needs
% the Image Processing Toolbox.

    [h, w] = size(mask);
    [X, Y] = meshgrid(linspace(1, w, grid), linspace(1, h, grid));
    grid_mask = interp2(double(mask), X, Y, 'linear', 0);

end

function [label, score] = classify_glyph(gray_crop, templates, labels)
% Name an isolated glyph by best overlap against the template bank.
%
% Returns the label and an intersection-over-union score on the 32x32
% grid. The score doubles as a confidence: on the provided test set
% correct matches score 0.42 to 0.95, while a crop holding the wrong
% thing scores below 0.2.

    label = '';
    score = 0;

    if isempty(gray_crop)
        return;
    end

    pixels = double(gray_crop);
    cutoff = (min(pixels(:)) + max(pixels(:))) / 2;
    ink = tight_crop_mask(pixels < cutoff);

    if isempty(ink)
        return;
    end

    grid  = size(templates, 3);
    query = normalize_glyph(ink, grid);

    for i = 1:numel(labels)
        for j = 1:size(templates, 2)
            template  = squeeze(templates(i, j, :, :));
            union_sum = sum(sum(max(query, template)));

            if union_sum > 0
                iou = sum(sum(min(query, template))) / union_sum;
            else
                iou = 0;
            end

            if iou > score
                score = iou;
                label = labels{i};
            end
        end
    end

end


function out = erode3(BW)
% 3x3 binary erosion. A pixel survives only if all 8 neighbours are set.
% Outside the image counts as background, matching scipy's default, so
% pixels on the border erode away.

    padded = false(size(BW) + 2);
    padded(2:end-1, 2:end-1) = logical(BW);

    [rows, cols] = size(BW);
    out = true(rows, cols);

    for dr = 0:2
        for dc = 0:2
            out = out & padded(dr + (1:rows), dc + (1:cols));
        end
    end

end

function out = dilate3(BW)
% 3x3 binary dilation. A pixel is set if any of its 8 neighbours is set.

    padded = false(size(BW) + 2);
    padded(2:end-1, 2:end-1) = logical(BW);

    [rows, cols] = size(BW);
    out = false(rows, cols);

    for dr = 0:2
        for dc = 0:2
            out = out | padded(dr + (1:rows), dc + (1:cols));
        end
    end

end
