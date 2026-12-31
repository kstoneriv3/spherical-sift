% octave ablation.m SIFTS_FOLDER FILE: describe given keypoints with each combination of the modifications.
% Names have three digits: samples, directions, orientation (1 = ours). "centred" has the first two modifications
% and an orientation window that is centred on the keypoint.
args = argv(); here = fileparts(mfilename('fullpath'));
addpath(genpath(args{1})); addpath(here);
load([args{2} '.in']);  % image, xy (pixels, first centre at 0), orientations
n = rows(xy);
P.octave = P.stage = P.gradientAngle = zeros(n,1);
P.sigma = ones(n,1)*2*pi/rows(image);
P.octaveOptPoints = P.imgOptPoints = xy(:,[2 1])+1;
P.octavePoints = P.imgPoints = round(P.imgOptPoints);
out = struct();
for k = 0:8
    ours = struct('samples', bitand(k,1)>0, 'directions', bitand(k,2)>0);
    name = sprintf('v%d%d%d', bitand(k,1)>0, bitand(k,2)>0, bitand(k,4)>0);
    if bitand(k,4), ours.orientations = orientations; end
    if k == 8, name = 'centred'; ours = struct('samples', true, 'directions', true, 'centred', true); end
    [L, Q] = getLSD(P, image, P.sigma(1), 36, 8, 4, ours);
    out.([name '_descriptors']) = single([L.gradientHistograms]');
    out.([name '_owner']) = Q.owner(:);
end
save('-mat7-binary', [args{2} '.out'], '-struct', 'out');
