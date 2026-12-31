function descriptor = computeRotatedDescriptor(angles, lengths, cells, bins)
% Histogram of 4 x 4 cells and 8 directions. Same result as the function of SIFTS, without its loops.
    [h, w] = size(angles);
    [x, y] = meshgrid(1:w, 1:h);
    lengths = lengths.*exp(-2*((x-(w+1)/2).^2+(y-(h+1)/2).^2)/(w*h));
    x = (x-.5)*cells/w-.5; y = (y-.5)*cells/h-.5; t = eps+bins*angles/(2*pi)-.5;
    descriptor = zeros(cells*cells*bins, 1);
    for i=0:1
        for j=0:1
            for k=0:1
                X = floor(x)+i; Y = floor(y)+j; T = floor(t)+k;
                valid = X>=0 & X<cells & Y>=0 & Y<cells;
                vote = lengths.*(1-abs(x-X)).*(1-abs(y-Y)).*(1-abs(t-T));
                index = 1+mod(T, bins)+bins*(X+cells*Y);
                descriptor += accumarray(index(valid), vote(valid), size(descriptor));
            end
        end
    end
end
