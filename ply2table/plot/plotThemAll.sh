gnuplot -c plotIt.gnu "../code/ply/20160615_K14_3D_3d_scaled_reduced.ply_501x501.txt" "K14.ps"
ps2pdf K14.ps
pdfcrop K14.pdf

gnuplot -c plotIt.gnu "../code/ply/20160615_K14_3D_3d_scaled_reduced.ply_501x501_45.000000.txt" "K14_rotate45.ps"
ps2pdf K14_rotate45.ps
pdfcrop K14_rotate45.pdf

rm -rf *.ps
rm -rf K14.pdf
rm -rf K14_rotate45.pdf

open K14-crop.pdf
open K14_rotate45-crop.pdf






