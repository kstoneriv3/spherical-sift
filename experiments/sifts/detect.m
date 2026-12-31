% octave detect.m SIFTS_FOLDER FILE: keypoints and descriptors of SIFTS from blurred images that Python has prepared.
args = argv(); here = fileparts(mfilename('fullpath'));
addpath(genpath(args{1})); addpath(here);
load([args{2} '.in']);  % images{octave,level}, sigmas, first (number of the first octave), contrast
n = rows(images);
for o = 1:n
    S.octaves(o).octave = o-1+first; S.octaves(o).k = 2^(1/3);
    for j = 1:6
        S.octaves(o).octaveContents(j) = struct('image', images{o,j}, 'stage', j-2, 'sigma', sigmas(o,j));
    end
end
S.numOctaves = n; S.octavesOffset = first; S.numStagesPerOctave = 6;
D = differenceOfGaussians(S);
P = findLocalExtrema(D, contrast);
keypoints = []; descriptors = zeros(0,128);  % keypoints: number, row, column, sigma, strength
for o = 1:n
    for j = 1:3
        chosen = find(P.octave == o-1+first & P.stage == j-1);
        if isempty(chosen), continue; end
        for f = fieldnames(P)', E.(f{1}) = P.(f{1})(chosen,:); end
        response = D.octaves(o).octaveContents(j+1).image;
        at = sub2ind(size(response), E.octavePoints(:,1), E.octavePoints(:,2));
        strength = abs(response(at))*2^((j-1)/3)*2^(o-1+first);
        [L, Q] = getLSD(E, images{o,j+1}, E.sigma(1), 36, 8, 4);
        [~, one, group] = unique(E.octaveOptPoints, 'rows', 'first');  % points refined to the same place count once
        i = one(group)(Q.owner(:));
        keypoints = [keypoints; chosen(i) E.imgOptPoints(i,:) E.sigma(i) strength(i)];
        descriptors = [descriptors; [L.gradientHistograms]'];
    end
end
save('-mat7-binary', [args{2} '.out'], 'keypoints', 'descriptors');
