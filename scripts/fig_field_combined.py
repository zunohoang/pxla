"""Hinh 4.5: stack the run_field.py outputs (rice mask, annual stress) into one report figure."""
from PIL import Image
a = Image.open('results/field/field_rice_mask.png').convert('RGB')
b = Image.open('results/field/field_stress_annual.png').convert('RGB')
scale = a.width/b.width*.75
b = b.resize((int(b.width*scale), int(b.height*scale)))
out = Image.new('RGB', (a.width, a.height+b.height+20), 'white')
out.paste(a, (0, 0)); out.paste(b, ((a.width-b.width)//2, a.height+20))
out.save('results/figures_ch4/Hinh_4_5_field.png')
