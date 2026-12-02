import sys
a=sys.argv[1:]; f=a[0]; g=lambda k,d: a[a.index(k)+1] if k in a else d; tag=g('--tag','')
if f=='run.py': print(f"{g('--task','')}_{g('--k','')}x{g('--L','1')}{'r' if '--randL' in a else ''}_d{g('--d','128')}_s{g('--seed','0')}{tag}")
elif f=='lm.py': print(f"lm_{g('--k','')}x{g('--L','1')}_d{g('--d','192')}_s{g('--seed','0')}{tag}")
else: print(f"retro_p{g('--passes','1')}_s{g('--seed','0')}{tag}")
