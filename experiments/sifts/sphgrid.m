function [phi, theta] = sphgrid(height, width)
% The one function that SIFTS takes from the YAW toolbox: longitude and colatitude of each pixel.
    [phi, theta] = meshgrid((0:width-1)*2*pi/width, ((1:height)-0.5)*pi/height);
end
