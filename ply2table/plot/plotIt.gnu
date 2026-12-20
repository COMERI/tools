      set   autoscale                        # scale axes automatically
      unset log                              # remove any log-scaling
      unset label                            # remove any previous labels
      set xtic auto                          # set xtics automatically
      set ytic auto                         # set ytics automatically
      set zrange [-4.0:60.0]
      set view 40,180,1
      set ticslevel 0
      unset ztics
      unset border                         # shows border lines or not

      set terminal postscript enhanced color lw 1 "Helvetica" 18
     
      set output ARG2
      set xlabel "x (cm)" offset 0, 0
      set ylabel "y (cm)" offset 0, 0
      set dgrid3d 251,251
      set hidden3d

      set cbrange [-2.0:10]      
      load 'blue-green-orange.plt'      
#      load 'moreland.plt'
      #splot   "K2_Nest_Dx0p5.txt" using 1:2:3 notitle with pm3d
      splot   ARG1 using 2:1:3 notitle with pm3d