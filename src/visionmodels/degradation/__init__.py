"""Pipelines de degradação determinística.

Trilha A (isolada, estilo COCO-C, 5 severidades): oclusão, iluminação,
resolução, defocus blur, motion blur, JPEG.
Trilha B (composta realista): Real-ESRGAN 2ª ordem + BSRGAN, 3 tiers.

Toda degradação é reprodutível por (seed, receita); imagens não são cacheadas.
"""
