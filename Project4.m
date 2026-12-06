clear;
close all;
clc;


%% 1. Call the original image
% Replace this for camera or path

I = imread('Test_Images/Testimage5.jpeg');

figure;
imshow(I, []);
title('Original Image')

%% 2. Convert image to grayscale
gray = convert_to_grayscale(I);

% Figure 1. Image in gray scale (comment after check)
figure;
imshow(gray, []);
title('Grayscale Image');

%% 3. Smooth image
I_smooth = smooth_by_integration(gray);

% Figure 2. Smooth the original image (comment after check)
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
binary_image = binary_threshold(I_smooth, 180);

figure;
imshow(binary_image);
title('Binary Image of the Card');

%% 6. Gradient -> dominant edge angle
[G, Angle, Gx, Gy] = image_gradient(binary_image);
[theta, theta_deg] = estimate_card_angle(G, Angle);

rotation_angle = theta_deg;
rotation_angle = mod(rotation_angle + 90, 180) - 90;

fprintf('Estimated angle: %.2f degrees\n', theta_deg);
fprintf('Rotation correction: %.2f degrees\n', rotation_angle);

%% 7. Rotate the ORIGINAL grayscale image
rotated_positive = rotate_image(gray, rotation_angle);
rotated_negative = rotate_image(gray, -rotation_angle);
rotate_binary    = rotate_image(binary_image, -rotation_angle);

figure;
subplot(1,3,1); imshow(gray, []);              title('Original Image');
subplot(1,3,2); imshow(rotated_positive, []);  title('Positive Rotation');
subplot(1,3,3); imshow(rotated_negative, []);  title('Negative Rotation');

% 7.1 Crop the card using connected-component analysis (8-connectivity)
% This BFS flood-fill labeling (same as Project4.m) is already O(rows*cols)
% and only needs to run once to find the single largest blob (the card),
% so it is kept unchanged.
[labels, num_components, areas, bbox] = connected_components(rotate_binary, 8);
[cropped_image, card_mask, bbox1] = crop_largest_component(rotated_negative, rotate_binary);

figure;
imshow(cropped_image, []);
title('Cropped Card');

%% 8. connected-component analysis to isolate the rank and the suit
% ASSUMPTIONS 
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

% 8.1 convert the cropped image into binary image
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
fprintf('Elapsed time (labeling+pick)  : %.4f seconds\n\n', elapsed);

figure;
subplot(1,2,1); imshow(label_to_rgb(info.labels)); title(['Labeled components (' num2str(connectivity) '-conn), ' info.used_corner]);
subplot(1,2,2); imshow(info.ink_mask);              title('Ink mask used for labeling');

figure;
subplot(1,2,1);
if ~isempty(rank_crop), imshow(rank_crop, []); end
title('Isolated Rank');

subplot(1,2,2);
if ~isempty(suit_crop), imshow(suit_crop, []); end
title('Isolated Suit');


%% functions

%% Convert image into gray scale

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

%% Integration to smooth images

function smoothed = smooth_by_integration(image_array)

    image_array = double(image_array);
    kernel = ones(3, 3) / 9.0;
    smoothed = conv2(image_array, kernel, 'same');

end

%% detect threshold in a histogram between two distributions. (separate
%black from black intensities)

function [threshold, mu, sigma] = gaussian_threshold(I)

    pixels = double(I(:));
    
    histogram = zeros(256, 1);
    for i = 1:length(pixels)
        intensity = round(pixels(i));
        histogram(intensity + 1) = histogram(intensity + 1) + 1;
    end
    histogram = histogram / sum(histogram);
    
    x = (0:255)';
    
    smooth_hist = conv(histogram, ones(5,1)/5, 'same');
    [~, peak1] = max(smooth_hist);
    
    temp = smooth_hist;
    exclusion = 20;
    temp(max(1,peak1-exclusion):min(256,peak1+exclusion)) = 0;
    [~, peak2] = max(temp);
    
    mu = sort([peak1-1, peak2-1]);
    sigma = [20, 20];
    
    for iter = 1:100
    
        g1 = exp(-0.5*((x-mu(1))/sigma(1)).^2) / sigma(1);
        g2 = exp(-0.5*((x-mu(2))/sigma(2)).^2) / sigma(2);
    
        p1 = g1 ./ (g1 + g2 + eps);
        p2 = g2 ./ (g1 + g2 + eps);
    
        mu_new(1) = sum(x .* histogram .* p1) / (sum(histogram .* p1) + eps);
        mu_new(2) = sum(x .* histogram .* p2) / (sum(histogram .* p2) + eps);
    
        sigma_new(1) = sqrt(sum(histogram .* p1 .* (x-mu_new(1)).^2) / (sum(histogram .* p1) + eps));
        sigma_new(2) = sqrt(sum(histogram .* p2 .* (x-mu_new(2)).^2) / (sum(histogram .* p2) + eps));
    
        sigma_new = max(sigma_new, 1);
    
        if max(abs(mu_new-mu)) < 0.01
            mu = mu_new;
            sigma = sigma_new;
            break;
        end
    
        mu = mu_new;
        sigma = sigma_new;
    
    end
    
    [mu, idx] = sort(mu);
    sigma = sigma(idx);
    
    g1 = exp(-0.5*((x-mu(1))/sigma(1)).^2) / sigma(1);
    g2 = exp(-0.5*((x-mu(2))/sigma(2)).^2) / sigma(2);
    
    range = find(x >= mu(1) & x <= mu(2));
    [~, idx] = min(abs(g1(range)-g2(range)));
    threshold = x(range(idx));

end

%% convert image in binary using the threshold find in the histogram

function binary_image = binary_threshold(image_array, threshold)

    image_array = double(image_array);
    [rows, cols] = size(image_array);
    binary_image = zeros(rows, cols);
    binary_image(image_array > threshold) = 1;

end

%% Apply gradient to find edges and angle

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

%% find the angles and rotate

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

%% component analysis 8 - connectivity (for larger objects)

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

function [rank_crop, suit_crop, info] = isolate_rank_suit(gray_card, binary_card, connectivity)
% Locates the rank and suit glyphs in the card's index corner using fast
% connected-component labeling (see assumptions A1-A6 in the main
% script).

    [rows, cols] = size(binary_card);

    % --- A4: index-box size as a fraction of the card -------------------
    CORNER_W_RATIO = 0.34;
    CORNER_H_RATIO = 0.3;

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
    max_area = round(0.45 * corner_w * corner_h);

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

        [labels_k, num_k, stats_k] = label_components(ink_mask, connectivity);
        raw_num_components(k) = num_k;

        keep = false(num_k,1);
        for n = 1:num_k
            bb = stats_k(n).BoundingBox; % [x,y,w,h]
            touches_border = (bb(1) <= 1) || (bb(2) <= 1) || ...
                             (bb(1)+bb(3)-1 >= corner_w) || (bb(2)+bb(4)-1 >= corner_h);

            if stats_k(n).Area >= min_area && stats_k(n).Area <= max_area && ~touches_border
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

    % --- A5: keep the two largest plausible glyphs, order top-to-bottom -
    areas = [best_stats(best_valid_idx).Area];
    [~, order] = sort(areas, 'descend');
    top2 = best_valid_idx(order(1:min(2,numel(order))));

    if numel(top2) >= 2
        rows_of_top2 = arrayfun(@(i) best_stats(i).BoundingBox(2), top2);
        [~, row_order] = sort(rows_of_top2);
        top2 = top2(row_order);
    end

    pad = 2;
    rank_crop = [];
    suit_crop = [];

    if numel(top2) >= 1
        rank_crop = crop_component(best_gray, best_stats(top2(1)), pad);
    end
    if numel(top2) >= 2
        suit_crop = crop_component(best_gray, best_stats(top2(2)), pad);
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
    info.labels = best_labels;
    info.stats = best_stats;
    info.ink_mask = best_ink_mask;

end
