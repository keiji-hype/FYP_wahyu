"""Namakan semula rajah simulasi selepas setiap larian.

Penggunaan (dalam folder yang sama dengan rajah):
    python namakan_rajah.py <N> <akhiran>

Contoh: selepas menjalankan Bardeen (metrik 4) dengan g = 0.5M:
    python namakan_rajah.py 4 g050
menukar  null_geodesics_4.pdf  ->  null_geodesics_4_g050.pdf  (dan .png),
begitu juga parallel_rays, bh_shadow, veff dan veff_vs_schwarzschild.

Akhiran yang digunakan dalam Bab 4 dan Lampiran:
  2 Reissner-Nordstrom : Q025  Q050  Q080
  3 Kottler            : L1em4 L1em3 L3em3
  4 Bardeen            : g025  g050  g070
  5 Schwarzschild-AdS  : l50   l20   l10
  6 Hayward            : l015  l025  l050
  7 Kiselev            : a0002 a0005 a002
  8 Mannheim-Kazanas   : y000  y002  y004
Schwarzschild (metrik 1) tidak perlu dinamakan semula.
"""
import os
import sys

SIMS = ['null_geodesics', 'parallel_rays', 'bh_shadow', 'veff', 'veff_vs_schwarzschild']


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    n, suffix = sys.argv[1], sys.argv[2].lstrip('_')
    renamed = 0
    for sim in SIMS:
        for ext in ('pdf', 'png'):
            old = f'{sim}_{n}.{ext}'
            new = f'{sim}_{n}_{suffix}.{ext}'
            if not os.path.exists(old):
                continue
            if os.path.exists(new):
                print(f'langkau: {new} sudah wujud')
                continue
            os.rename(old, new)
            print(f'{old} -> {new}')
            renamed += 1
    if renamed == 0:
        print('Tiada fail dinamakan semula. Pastikan anda berada dalam folder rajah.')


if __name__ == '__main__':
    main()
